"""Repaired DHF-MER network for pre-extracted utterance features."""

from __future__ import annotations

import torch
from torch import nn

from models.MoE import MLP, MoE
from models.attention_womask import Attention_WOmask
from models.feature_calibration import Feature_Calibration
from models.multimodal_dynamic_fusion import MultiModalDynamicFusion
from modules.AttentionLayer import AttentionLayer


class DHF_MER(nn.Module):
    def __init__(self, args, audio_dim: int, text_dim: int, visual_dim: int, num_labels: int):
        super().__init__()
        hidden = args.d_l
        if hidden % args.num_heads != 0:
            raise ValueError("d_l must be divisible by num_heads")

        self.num_labels = num_labels
        self.audio_projection = nn.Linear(audio_dim, hidden)
        self.text_projection = nn.Linear(text_dim, hidden)
        self.visual_projection = nn.Linear(visual_dim, hidden)
        self.audio_dropout = nn.Dropout(args.dropout_prob)
        self.text_dropout = nn.Dropout(args.dropout_prob)
        self.visual_dropout = nn.Dropout(args.dropout_prob)

        def attention(cross=False):
            return AttentionLayer(
                hidden,
                args.num_heads,
                is_cross_attention=cross,
                attdropout=args.attn_dropout,
                mlpdropout=args.dropout_prob,
            )

        self.self_att_t = attention()
        self.cross_att_t_a = attention(True)
        self.cross_att_t_v = attention(True)
        self.self_att_a = attention()
        self.cross_att_a_t = attention(True)
        self.cross_att_a_v = attention(True)
        self.self_att_v = attention()
        self.cross_att_v_t = attention(True)
        self.cross_att_v_a = attention(True)

        self.text_calibration = Feature_Calibration(text_dim, hidden)
        self.audio_calibration = Feature_Calibration(audio_dim, hidden)
        self.visual_calibration = Feature_Calibration(visual_dim, hidden)

        self.moe_t = MoE(hidden * 3, hidden, args.experts_t, hidden, MLP, k=args.k)
        self.moe_a = MoE(hidden * 3, hidden, args.experts_a, hidden, MLP, k=args.k)
        self.moe_v = MoE(hidden * 3, hidden, args.experts_v, hidden, MLP, k=args.k)
        self.dynamic_fusion = MultiModalDynamicFusion(hidden)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=args.num_heads,
            dim_feedforward=hidden * 4,
            dropout=args.dropout_prob,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.hierarchical_encoder = nn.TransformerEncoder(encoder_layer, num_layers=args.layers)

        self.coarse_attention = Attention_WOmask(hidden, hidden, dropout=args.dropout_prob)
        self.fine_attention = Attention_WOmask(hidden, hidden, dropout=args.dropout_prob)
        self.fusion_projection = nn.Linear(hidden * 2, hidden)
        self.text_hierarchy = nn.Linear(hidden * 2, hidden)
        self.audio_hierarchy = nn.Linear(hidden * 2, hidden)
        self.visual_hierarchy = nn.Linear(hidden * 2, hidden)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(args.dropout_prob),
            nn.Linear(hidden * 2, num_labels),
        )
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _valid(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if features.shape[:2] != mask.shape:
            raise ValueError(f"Feature/mask mismatch: {features.shape[:2]} vs {mask.shape}")
        return features.reshape(-1, features.size(-1))[mask.reshape(-1).bool()]

    def forward(self, audio, text, visual, mask):
        # Dataloaders return [time, batch, dim]. Attention blocks use [batch, time, dim].
        audio = audio.permute(1, 0, 2)
        text = text.permute(1, 0, 2)
        visual = visual.permute(1, 0, 2)

        projected_audio = self.audio_dropout(self.audio_projection(audio))
        projected_text = self.text_dropout(self.text_projection(text))
        projected_visual = self.visual_dropout(self.visual_projection(visual))

        self_text = self.self_att_t(projected_text, mask)
        text_from_audio = self.cross_att_t_a(projected_text, None, projected_audio, mask)
        text_from_visual = self.cross_att_t_v(projected_text, None, projected_visual, mask)
        self_audio = self.self_att_a(projected_audio, mask)
        audio_from_text = self.cross_att_a_t(projected_audio, None, projected_text, mask)
        audio_from_visual = self.cross_att_a_v(projected_audio, None, projected_visual, mask)
        self_visual = self.self_att_v(projected_visual, mask)
        visual_from_text = self.cross_att_v_t(projected_visual, None, projected_text, mask)
        visual_from_audio = self.cross_att_v_a(projected_visual, None, projected_audio, mask)

        self_text, text_from_audio, text_from_visual = self.text_calibration(
            text, self_text, text_from_audio, text_from_visual, mask
        )
        self_audio, audio_from_text, audio_from_visual = self.audio_calibration(
            audio, self_audio, audio_from_text, audio_from_visual, mask
        )
        self_visual, visual_from_text, visual_from_audio = self.visual_calibration(
            visual, self_visual, visual_from_text, visual_from_audio, mask
        )

        coarse_t = self._valid(self_text, mask)
        coarse_a = self._valid(self_audio, mask)
        coarse_v = self._valid(self_visual, mask)
        fine_t_input = torch.cat(
            [coarse_t, self._valid(text_from_audio, mask), self._valid(text_from_visual, mask)], dim=-1
        )
        fine_a_input = torch.cat(
            [coarse_a, self._valid(audio_from_text, mask), self._valid(audio_from_visual, mask)], dim=-1
        )
        fine_v_input = torch.cat(
            [coarse_v, self._valid(visual_from_text, mask), self._valid(visual_from_audio, mask)], dim=-1
        )

        fine_t, moe_t = self.moe_t(fine_t_input)
        fine_a, moe_a = self.moe_a(fine_a_input)
        fine_v, moe_v = self.moe_v(fine_v_input)
        fine_t, fine_a, fine_v, modality_weights = self.dynamic_fusion(fine_t, fine_a, fine_v)

        hierarchy = torch.stack(
            [coarse_t, fine_t, coarse_a, fine_a, coarse_v, fine_v], dim=1
        )
        hierarchy = self.hierarchical_encoder(hierarchy)
        coarse_weights, coarse_fused = self.coarse_attention(
            hierarchy[:, 0], hierarchy[:, 2], hierarchy[:, 4]
        )
        _, fine_fused = self.fine_attention(
            hierarchy[:, 1], hierarchy[:, 3], hierarchy[:, 5]
        )
        coarse_fine = self.fusion_projection(torch.cat([coarse_fused, fine_fused], dim=-1))

        modality_features = torch.stack(
            [
                self.text_hierarchy(torch.cat([hierarchy[:, 0], hierarchy[:, 1]], dim=-1)),
                self.audio_hierarchy(torch.cat([hierarchy[:, 2], hierarchy[:, 3]], dim=-1)),
                self.visual_hierarchy(torch.cat([hierarchy[:, 4], hierarchy[:, 5]], dim=-1)),
            ],
            dim=-1,
        )
        weighted_modalities = torch.matmul(modality_features, coarse_weights).squeeze(-1)
        representation = torch.cat([coarse_fine, weighted_modalities], dim=-1)
        logits = self.classifier(representation)
        moe_loss = moe_t + moe_a + moe_v
        contrastive_features = [fine_a.unsqueeze(1), fine_t.unsqueeze(1), fine_v.unsqueeze(1)]
        return moe_loss, logits, representation, contrastive_features, modality_weights
