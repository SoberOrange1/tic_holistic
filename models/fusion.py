"""
Multi-stream fusion: ViT+TCN on crops, TCN on blendshapes, MotionPatches ViT on face mesh,
MotionPatches ViT on body pose (holistic JSON).

Only modules listed in ``active_streams`` are constructed. Embeddings concatenate in that
order, then a shared classifier runs (per-frame or clip-level).

**Training default** (see ``train_three_stream``): ``body`` is required; at least one of
``vit`` / ``blend`` / ``landmark`` is required.

**Temporal aggregation in ``per_frame=True`` mode (matches sliding-window length ``T``):**

* **``vit``** — ViT per frame → TCN over time → output is a **length-``T``** feature sequence
  ``[B, D_vit, T]`` (one vector per window timestep).
* **``blend``** — TCN over blend coefficients → **length-``T``** sequence ``[B, D_blend, T]``.
* **``landmark``** / **``body``** — MotionPatches+ViT sees the **whole window** ``[B, T, …]``.
  Embeddings use **global mean pool over ViT tokens** (``forward_features`` → ``[B, D]``), same
  idea as ``youtube_body/.../motion_encoder`` clip features. In **``per_frame=True``**, that
  clip vector is **broadcast along time** to ``[B, D, T]`` so it fuses with vit/blend per frame
  while motion remains window-level (not per-frame MotionPatches raster).
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import transforms

from holistic.models.body_motion_patches_encoder import BodyMotionPatchesEncoder
from holistic.models.face_motion_patches_encoder import FaceMotionPatchesEncoder
from holistic.models.encoders import ViTFrameEncoder, TemporalTCN

_STREAMS = frozenset({"vit", "blend", "landmark", "body"})


class ThreeStreamFusionModel(nn.Module):
    """
    ``active_streams``: tuple of names in concat order, each from
    ``('vit', 'blend', 'landmark', 'body')``.

    Face ``landmark``: ``[B, C, T, N]`` with ``C`` 3 or 7 -> ``FaceMotionPatchesEncoder``.
    Body ``body``: ``[B, C, T, 33]`` with ``C`` 3 or 7 -> ``BodyMotionPatchesEncoder``.

    ``vit_face_valid`` (optional): ``[B, T]`` in ``{0, 1}``. Zeros ViT frame features before TCN.
    """

    def __init__(
        self,
        num_classes: int,
        active_streams: Tuple[str, ...],
        vit_encoder: Optional[ViTFrameEncoder] = None,
        vit_tcn_config: Optional[dict] = None,
        blend_tcn_config: Optional[dict] = None,
        landmark_net: Optional[FaceMotionPatchesEncoder] = None,
        body_net: Optional[BodyMotionPatchesEncoder] = None,
        classifier_hidden: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.active_streams = tuple(active_streams)
        for s in self.active_streams:
            if s not in _STREAMS:
                raise ValueError(f"Unknown stream: {s}; use one of {sorted(_STREAMS)}")
        if len(set(self.active_streams)) != len(self.active_streams):
            raise ValueError("active_streams must be unique")

        if "vit" in self.active_streams:
            if vit_encoder is None or vit_tcn_config is None:
                raise ValueError("vit stream requires vit_encoder and vit_tcn_config")
            self.vit_encoder = vit_encoder
            self.vit_tcn = TemporalTCN(copy.deepcopy(vit_tcn_config))
        else:
            self.vit_encoder = None
            self.vit_tcn = None

        if "blend" in self.active_streams:
            if blend_tcn_config is None:
                raise ValueError("blend stream requires blend_tcn_config")
            self.blend_tcn = TemporalTCN(copy.deepcopy(blend_tcn_config))
        else:
            self.blend_tcn = None

        if "landmark" in self.active_streams:
            if landmark_net is None:
                raise ValueError("landmark stream requires landmark_net")
            self.landmark_net = landmark_net
            self._lm_dim = landmark_net._feat_dim
        else:
            self.landmark_net = None
            self._lm_dim = 0

        if "body" in self.active_streams:
            if body_net is None:
                raise ValueError("body stream requires body_net")
            self.body_net = body_net
            self._body_dim = body_net._feat_dim
        else:
            self.body_net = None
            self._body_dim = 0

        fusion_dim = 0
        if self.vit_tcn is not None:
            fusion_dim += self.vit_tcn.output_dim
        if self.blend_tcn is not None:
            fusion_dim += self.blend_tcn.output_dim
        if self.landmark_net is not None:
            fusion_dim += self._lm_dim
        if self.body_net is not None:
            fusion_dim += self._body_dim

        if fusion_dim == 0:
            raise ValueError("At least one stream must be active")

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, classifier_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, num_classes),
        )

    def _apply_vit_face_mask(
        self,
        vit_feat: torch.Tensor,
        vit_face_valid: Optional[torch.Tensor],
        B: int,
        T: int,
    ) -> torch.Tensor:
        """Zero ViT frame features before TCN where ``vit_face_valid`` is 0."""
        if vit_face_valid is None:
            return vit_feat
        m = vit_face_valid
        if m.dim() == 1:
            m = m.unsqueeze(0).expand(B, -1)
        if m.shape != (B, T):
            raise ValueError(
                f"vit_face_valid must be [B,T] or [T]; got {tuple(m.shape)} for B={B} T={T}"
            )
        m = m.to(device=vit_feat.device, dtype=vit_feat.dtype).clamp(0.0, 1.0)
        return vit_feat * m.unsqueeze(1)

    def encode_vit_stream(
        self,
        frame_tensor_sequence: torch.Tensor,
        vit_face_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """[B,T,C,H,W] -> segment embedding [B, D_vit]."""
        assert self.vit_encoder is not None and self.vit_tcn is not None
        B, T, C, H, W = frame_tensor_sequence.shape
        flat = frame_tensor_sequence.view(-1, C, H, W)
        pil_images = [transforms.ToPILImage()(frm.cpu()) for frm in flat]
        cls_emb = self.vit_encoder(pil_images)
        vit_feat = cls_emb.view(B, T, -1).transpose(1, 2)
        vit_feat = self._apply_vit_face_mask(vit_feat, vit_face_valid, B, T)
        vit_seq, _ = self.vit_tcn(vit_feat, return_sequence=True)
        return vit_seq.mean(dim=-1)

    def encode_blend_stream(self, blendshape_sequence: torch.Tensor) -> torch.Tensor:
        """[B, D, T] -> segment embedding [B, D_blend]."""
        assert self.blend_tcn is not None
        blend_seq, _ = self.blend_tcn(blendshape_sequence, return_sequence=True)
        return blend_seq.mean(dim=-1)

    def encode_landmark_stream(self, landmark_tensor: torch.Tensor) -> torch.Tensor:
        """``landmark_tensor`` [B, C, T, N] (C is 3 or 7) -> clip embedding."""
        assert self.landmark_net is not None
        x = landmark_tensor.permute(0, 2, 3, 1)
        return self.landmark_net.forward_features(x)

    def encode_body_stream(self, body_tensor: torch.Tensor) -> torch.Tensor:
        """``body_tensor`` [B, C, T, J] -> clip embedding (``C`` is 3 or 7)."""
        assert self.body_net is not None
        x = body_tensor.permute(0, 2, 3, 1)
        return self.body_net.forward_features(x)

    def _infer_t_steps(
        self,
        frame_tensor: Optional[torch.Tensor],
        blend_tensor: Optional[torch.Tensor],
        landmark_tensor: Optional[torch.Tensor],
        body_tensor: Optional[torch.Tensor],
    ) -> int:
        t_steps: Optional[int] = None
        if frame_tensor is not None:
            t_steps = frame_tensor.shape[1]
        elif blend_tensor is not None:
            t_steps = blend_tensor.shape[-1]
        elif landmark_tensor is not None:
            t_steps = landmark_tensor.shape[2]
        elif body_tensor is not None:
            t_steps = body_tensor.shape[2]
        if t_steps is None or t_steps < 1:
            raise ValueError(
                "per_frame forward needs at least one stream tensor with time dimension"
            )
        return t_steps

    def forward(
        self,
        frame_tensor: Optional[torch.Tensor] = None,
        blend_tensor: Optional[torch.Tensor] = None,
        landmark_tensor: Optional[torch.Tensor] = None,
        body_tensor: Optional[torch.Tensor] = None,
        vit_face_valid: Optional[torch.Tensor] = None,
        return_embeddings: bool = False,
        per_frame: bool = False,
    ):
        if not per_frame:
            parts: List[torch.Tensor] = []
            emb_dict: Dict[str, torch.Tensor] = {}

            if "vit" in self.active_streams:
                if frame_tensor is None:
                    raise ValueError("active vit stream requires frame_tensor [B,T,C,H,W]")
                e = self.encode_vit_stream(frame_tensor, vit_face_valid=vit_face_valid)
                parts.append(e)
                emb_dict["vit"] = e
            if "blend" in self.active_streams:
                if blend_tensor is None:
                    raise ValueError("active blend stream requires blend_tensor [B,D,T]")
                e = self.encode_blend_stream(blend_tensor)
                parts.append(e)
                emb_dict["blend"] = e
            if "landmark" in self.active_streams:
                if landmark_tensor is None:
                    raise ValueError(
                        "active landmark stream requires landmark_tensor [B,C,T,N]"
                    )
                e = self.encode_landmark_stream(landmark_tensor)
                parts.append(e)
                emb_dict["landmark"] = e
            if "body" in self.active_streams:
                if body_tensor is None:
                    raise ValueError(
                        "active body stream requires body_tensor [B,C,T,33]"
                    )
                e = self.encode_body_stream(body_tensor)
                parts.append(e)
                emb_dict["body"] = e

            fused = torch.cat(parts, dim=-1)
            logits = self.classifier(fused)
            if return_embeddings:
                return logits, emb_dict
            return logits

        t_steps = self._infer_t_steps(
            frame_tensor, blend_tensor, landmark_tensor, body_tensor
        )

        seq_parts: List[torch.Tensor] = []
        emb_dict_pf: Dict[str, torch.Tensor] = {}

        if "vit" in self.active_streams:
            if frame_tensor is None:
                raise ValueError("active vit stream requires frame_tensor [B,T,C,H,W]")
            assert self.vit_encoder is not None and self.vit_tcn is not None
            B, T, C, H, W = frame_tensor.shape
            if T != t_steps:
                raise ValueError("vit time length mismatch in per_frame mode")
            flat = frame_tensor.view(-1, C, H, W)
            pil_images = [transforms.ToPILImage()(frm.cpu()) for frm in flat]
            cls_emb = self.vit_encoder(pil_images)
            vit_feat = cls_emb.view(B, T, -1).transpose(1, 2)
            vit_feat = self._apply_vit_face_mask(vit_feat, vit_face_valid, B, T)
            vit_seq, _ = self.vit_tcn(vit_feat, return_sequence=True)
            seq_parts.append(vit_seq)
            emb_dict_pf["vit"] = vit_seq

        if "blend" in self.active_streams:
            if blend_tensor is None:
                raise ValueError("active blend stream requires blend_tensor [B,D,T]")
            if blend_tensor.shape[-1] != t_steps:
                raise ValueError("blend time length mismatch in per_frame mode")
            assert self.blend_tcn is not None
            blend_seq, _ = self.blend_tcn(blend_tensor, return_sequence=True)
            seq_parts.append(blend_seq)
            emb_dict_pf["blend"] = blend_seq

        if "landmark" in self.active_streams:
            if landmark_tensor is None:
                raise ValueError(
                    "active landmark stream requires landmark_tensor [B,C,T,N]"
                )
            if landmark_tensor.shape[2] != t_steps:
                raise ValueError("landmark time length mismatch in per_frame mode")
            e_clip = self.encode_landmark_stream(landmark_tensor)
            e_pf = e_clip.unsqueeze(-1).expand(-1, -1, t_steps)
            seq_parts.append(e_pf)
            emb_dict_pf["landmark"] = e_pf

        if "body" in self.active_streams:
            if body_tensor is None:
                raise ValueError(
                    "active body stream requires body_tensor [B,C,T,33]"
                )
            if body_tensor.shape[2] != t_steps:
                raise ValueError("body time length mismatch in per_frame mode")
            e_clip = self.encode_body_stream(body_tensor)
            e_pf = e_clip.unsqueeze(-1).expand(-1, -1, t_steps)
            seq_parts.append(e_pf)
            emb_dict_pf["body"] = e_pf

        fused_t = torch.cat(seq_parts, dim=1)
        b, d, tlen = fused_t.shape
        x = fused_t.transpose(1, 2).reshape(b * tlen, d)
        logits_pf = self.classifier(x).view(b, tlen, -1)
        if return_embeddings:
            return logits_pf, emb_dict_pf
        return logits_pf
