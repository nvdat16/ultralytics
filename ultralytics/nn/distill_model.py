# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import importlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.nn.lce import LIGHT_CONDITIONS, LightConditionEncoder, fuse_light_conditions
from ultralytics.nn.modules.block import ResNetBlock
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Detect
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.utils.patches import torch_load
from ultralytics.utils.torch_utils import copy_attr

from .tasks import load_checkpoint


class FeatureHook:
    """Picklable forward hook that stores layer output into a shared dict."""

    def __init__(self, feat_dict: dict, idx: int) -> None:
        """Initialize the hook with the shared feature dict and the key (feature level) to store outputs under."""
        self.feat_dict = feat_dict
        self.idx = idx

    def __call__(self, module: nn.Module, inputs: tuple, output) -> None:
        """Store the layer's forward output into the shared feature dict under its index.

        The output is a tensor for neck layers but a tuple/dict for the Detect head, so it is left untyped.
        """
        self.feat_dict[self.idx] = output


class DiffKD(nn.Module):
    """Diffusion-based feature distillation (DiffKD, Huang et al., NeurIPS 2023, https://arxiv.org/abs/2305.15712).

    A light diffusion model learns to denoise teacher features. The projected student feature is partially noised by a
    learned signal ratio and denoised with a few DDIM steps, so the student only has to match the denoised feature.
    Teacher features wider than the student are compressed by a 1x1 autoencoder first.

    Attributes:
        steps (int): Number of DDIM denoising steps applied to the student feature.
        encoder (nn.Module | None): Teacher feature encoder, None when the teacher is not wider than the student.
        decoder (nn.Module | None): Teacher feature decoder trained with a reconstruction loss.
        trans (nn.Conv2d): 1x1 convolution aligning student channels to the (encoded) teacher channels.
        time_embedding (nn.Embedding): Per-timestep channel offset of the denoiser input.
        denoiser (nn.Sequential): Noise prediction network.
        noise_adapter (nn.Sequential): Predicts the signal ratio kept when noising the student feature.
        proj (Conv): Projection of the denoised student feature.
        cond_proj (nn.Sequential | None): Embedding of the light condition added to the denoiser input, zero at init.

    Examples:
        >>> kd = DiffKD(c_s=128, c_t=256)
        >>> loss = kd(torch.randn(2, 128, 20, 20), torch.randn(2, 256, 20, 20))
    """

    def __init__(self, c_s: int, c_t: int, steps: int = 5, timesteps: int = 1000, cond_channels: int = 0):
        """Initialize DiffKD for one feature level.

        Args:
            c_s (int): Student feature channels.
            c_t (int): Teacher feature channels.
            steps (int): Number of DDIM denoising steps applied to the student feature.
            timesteps (int): Number of diffusion training timesteps.
            cond_channels (int): Channels of the light condition fed to the denoiser, 0 for none.
        """
        super().__init__()
        self.steps = steps
        self.encoder = self.decoder = None
        if c_t > c_s:
            self.encoder = Conv(c_t, c_t // 2, 1, act=False)
            self.decoder = nn.Conv2d(c_t // 2, c_t, 1)
            c_t //= 2
        self.trans = nn.Conv2d(c_s, c_t, 1)
        self.time_embedding = nn.Embedding(timesteps, c_t)
        self.denoiser = nn.Sequential(
            ResNetBlock(c_t, c_t // 4), ResNetBlock(c_t, c_t // 4), Conv(c_t, c_t, 1, act=False)
        )
        self.noise_adapter = nn.Sequential(
            ResNetBlock(c_t, c_t // 4), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_t, 2), nn.Softmax(1)
        )
        self.proj = Conv(c_t, c_t, 1, act=False)
        self.cond_proj = None
        if cond_channels:
            self.cond_proj = nn.Sequential(nn.Conv2d(cond_channels, c_t, 1), nn.GELU(), nn.Conv2d(c_t, c_t, 1))
            nn.init.zeros_(self.cond_proj[-1].weight)  # start as the unconditional denoiser
            nn.init.zeros_(self.cond_proj[-1].bias)
        betas = torch.linspace(1e-4, 0.02, timesteps)  # linear DDPM schedule
        self.register_buffer("alphas_cumprod", torch.cumprod(1 - betas, 0), persistent=False)

    def denoise(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Predict the noise in x at timestep t (scalar or per-sample), given an embedded light condition."""
        x = x + self.time_embedding(t)[..., None, None]
        return self.denoiser(x if cond is None else x + cond)

    def forward(
        self,
        student_feat: torch.Tensor,
        teacher_feat: torch.Tensor,
        weight: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the denoised-student MSE plus the diffusion and autoencoder training losses.

        Args:
            student_feat (torch.Tensor): Student feature of shape (N, C_s, H, W).
            teacher_feat (torch.Tensor): Teacher feature of shape (N, C_t, H, W).
            weight (torch.Tensor, optional): Spatial weight (N, 1, H, W) of the denoised-student MSE.
            cond (torch.Tensor, optional): Light condition (N, cond_channels, H', W') of the denoiser.

        Returns:
            (torch.Tensor): Scalar DiffKD loss.
        """
        loss = 0.0
        if self.encoder is not None:
            hidden = self.encoder(teacher_feat)
            loss = F.mse_loss(self.decoder(hidden), teacher_feat)
            teacher_feat = hidden.detach()

        # Noise the student feature by a learned signal ratio, then run the low-noise half of 2*steps DDIM steps
        x = self.trans(student_feat)
        if cond is not None:  # embed the light condition once on the feature grid
            cond = self.cond_proj(F.adaptive_avg_pool2d(cond, x.shape[2:]).to(x.dtype))
        a = self.noise_adapter(x)[:, :1, None, None]
        x = a * x + (1 - a) * torch.randn_like(x)
        acp = self.alphas_cumprod
        ratio = len(acp) // (2 * self.steps)
        for t in range((self.steps - 1) * ratio, -1, -ratio):
            eps = self.denoise(x, torch.tensor(t, device=x.device), cond)
            a_t, a_prev = acp[t], acp[t - ratio] if t >= ratio else acp.new_tensor(1.0)
            x = a_prev.sqrt() * (x - (1 - a_t).sqrt() * eps) / a_t.sqrt() + (1 - a_prev).sqrt() * eps
        err = (self.proj(x) - teacher_feat).pow(2)
        loss = loss + (err if weight is None else err * weight).mean()

        # Train the denoiser to predict the noise added to teacher features
        noise = torch.randn_like(teacher_feat)
        t = torch.randint(0, len(acp), (teacher_feat.shape[0],), device=teacher_feat.device)
        a_t = acp[t][:, None, None, None]
        return loss + F.mse_loss(self.denoise(a_t.sqrt() * teacher_feat + (1 - a_t).sqrt() * noise, t, cond), noise)


class DistillationModel(nn.Module):
    """YOLO knowledge distillation model.

    This class wraps a teacher-student pair for knowledge distillation training. Features are extracted from both models
    via forward hooks for distillation. The teacher is either a YOLO checkpoint, distilled at the Detect head inputs, or
    an image enhancement model described by a YAML file (see `load_enhancer`), distilled at the configured layer pairs.

    Attributes:
        teacher_model (nn.Module): Frozen teacher model providing features.
        student_model (nn.Module): Trainable student model being distilled.
        feats_idx (list): Student layer indices for feature extraction.
        teacher_feats_idx (list): Teacher layer indices (YOLO) or module names (enhancement teacher) at the same levels.
        teacher_imgsz (int | None): Input size of an enhancement teacher, None to feed it the student batch as is.
        layer_weights (list[float]): Per-level weights of the DiffKD loss.
        darkness_weight (str | None): Spatial DiffKD loss weight from the LCE: 'darkness' (1 - L), 'residual'
            (illumination gained by the enhancement teacher) or None.
        light_condition (str | None): Fusion mode of the input and enhanced illumination maps conditioning the
            KD-Diffusion denoiser (see `fuse_light_conditions`), or None.
        lce (LightConditionEncoder | None): Training-only LCE, used when darkness_weight or light_condition is set
            and the student has no LCE of its own; it is not part of the saved student.
        projector (nn.ModuleList): Per-level MLP projectors (`distill_loss="sl2"`) or DiffKD modules
            (`distill_loss="diffkd"`) aligning student features to the teacher.
        dis (float): Distillation loss weight factor.

    Methods:
        get_distill_layers: Auto-detect distillation feature layers from the Detect head.
        load_enhancer: Build an image enhancement teacher and its layer pairs from a YAML file.
        forward: Run the student model, or compute the combined loss when given a training batch.
        loss: Compute combined detection and distillation loss.
        loss_sl2: Compute score-weighted L2 distillation loss for a feature pair (`distill_loss="sl2"`).
        decouple_outputs: Normalize teacher/student head outputs across train/val formats.
        fuse: Fuse and return the student model for inference and export.
        train: Set training mode while keeping teacher frozen.

    Examples:
        Train a student model with knowledge distillation from a larger teacher (the trainer builds the
        DistillationModel internally when the ``distill_model`` argument is set)
        >>> from ultralytics import YOLO
        >>> model = YOLO("yolo26n.pt")
        >>> model.train(data="coco8.yaml", distill_model="yolo26s.pt")
    """

    def __init__(self, teacher_model: str | Path | nn.Module, student_model: nn.Module):
        """Initialize the distillation model with teacher, student, and feature extraction hooks.

        Args:
            teacher_model (str | Path | nn.Module): Teacher YOLO checkpoint path or module, or the YAML file of an
                image enhancement teacher.
            student_model (nn.Module): Student model module to be trained.
        """
        super().__init__()
        ch = student_model.yaml.get("channels", 3)
        self.teacher_imgsz = self.darkness_weight = self.light_condition = self.lce = None
        if isinstance(teacher_model, (str, Path)) and Path(teacher_model).suffix in {".yaml", ".yml"}:
            if student_model.args.distill_loss != "diffkd":
                raise ValueError(
                    "Image enhancement teachers have no detection scores and require distill_loss='diffkd'"
                )
            teacher_model, cfg = self.load_enhancer(teacher_model)
            self.teacher_imgsz, self.darkness_weight = cfg.get("imgsz"), cfg.get("darkness_weight")
            self.light_condition = cfg.get("light_condition")
            if self.darkness_weight not in {None, False, "darkness", "residual"}:
                raise ValueError(f"Invalid darkness_weight='{self.darkness_weight}', expected 'darkness' or 'residual'")
            if self.light_condition not in {None, False, *LIGHT_CONDITIONS}:
                raise ValueError(
                    f"Invalid light_condition='{self.light_condition}', expected one of {[*LIGHT_CONDITIONS]}"
                )
            if (self.darkness_weight or self.light_condition) and getattr(student_model.model[0], "lce", None) is None:
                self.lce = LightConditionEncoder(ch, **cfg.get("lce", {}))  # training only, see class attributes
            layers = cfg["layers"]
            self.teacher_feats_idx, self.feats_idx = [x[0] for x in layers], [x[1] for x in layers]
            self.layer_weights = [x[2] if len(x) > 2 else 1.0 for x in layers]
            n = len(layers)  # every pair is a feature level
        else:
            if isinstance(teacher_model, (str, Path)):
                teacher_model = load_checkpoint(teacher_model)[0]
                if teacher_model.yaml.get("channels", 3) != ch:
                    weights = teacher_model
                    teacher_model = type(weights)(weights.yaml.copy(), ch=ch, nc=weights.yaml["nc"], verbose=False)
                    teacher_model.load(weights)
            self.feats_idx = self.get_distill_layers(student_model)
            self.teacher_feats_idx = self.get_distill_layers(teacher_model)
            if len(self.feats_idx) != len(self.teacher_feats_idx):
                raise ValueError("Teacher and student detection heads must have the same number of feature levels")
            n = len(self.feats_idx) - 1  # neck levels; the last level is the Detect head
            self.layer_weights = [1.0] * n
        device = next(student_model.parameters()).device
        self.teacher_model = teacher_model.to(device)
        self._freeze_teacher()
        self.student_model = student_model

        # Hook-based feature capture: identical for teacher and student
        self._teacher_feats: dict[int, torch.Tensor] = {}
        self._student_feats: dict[int, torch.Tensor] = {}
        self._teacher_hooks: list = []
        self._student_hooks: list = []
        self._register_feature_hooks()

        # Get feature dimensions via dummy forward pass (hooks capture outputs)
        imgsz = student_model.args.imgsz
        student_model.eval()
        with torch.no_grad():
            im = torch.zeros(2, ch, imgsz, imgsz, device=device)
            self._teacher_forward(im)
            student_model(im)
        student_model.train()
        teacher_output = [self._teacher_feats[i] for i in range(len(self.feats_idx))]
        student_output = [self._student_feats[i] for i in range(len(self.feats_idx))]

        copy_attr(self, student_model)
        self.dis = self.student_model.args.dis
        distill_loss = self.student_model.args.distill_loss
        if distill_loss not in {"sl2", "diffkd"}:
            raise ValueError(f"Invalid distill_loss='{distill_loss}', expected 'sl2' or 'diffkd'")
        projectors = []
        for student_out, teacher_out in zip(student_output[:n], teacher_output[:n]):
            student_dim = self.decouple_outputs(student_out).shape[1]
            teacher_dim = self.decouple_outputs(teacher_out).shape[1]
            projectors.append(
                DiffKD(student_dim, teacher_dim, cond_channels=LIGHT_CONDITIONS.get(self.light_condition, 0))
                if distill_loss == "diffkd"
                else nn.Sequential(
                    nn.Conv2d(student_dim, teacher_dim, kernel_size=1, stride=1, padding=0),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(teacher_dim, teacher_dim, kernel_size=1, stride=1, padding=0),
                )
            )
        self.projector = nn.ModuleList(projectors).to(device)
        if self.lce is not None:
            self.lce.to(device)

    def __getstate__(self):
        """Return a copy of state for pickling without captured features or hook handles.

        Clears the feature dicts in place (rather than replacing the attributes) because the registered
        FeatureHooks share these exact dict objects; otherwise a deepcopy/pickle of a mid-training model would
        still reach the hook-held tensors (which carry grad_fn and cannot be deep-copied).
        """
        self._teacher_feats.clear()
        self._student_feats.clear()
        state = self.__dict__.copy()
        state["_teacher_hooks"] = []
        state["_student_hooks"] = []
        return state

    def __setstate__(self, state):
        """Clear stale features and hooks, and re-register forward hooks after unpickling."""
        state.setdefault("teacher_feats_idx", state["feats_idx"])  # checkpoints saved before teacher_feats_idx
        self.__dict__.update(state)
        self._teacher_feats = {}
        self._student_feats = {}
        self._register_feature_hooks()

    def _remove_feature_hooks(self) -> None:
        """Remove any previously registered feature-capture hooks."""
        for handle in self._student_hooks:
            handle.remove()
        self._student_hooks.clear()
        if self.teacher_model is not None:
            for handle in self._teacher_hooks:
                handle.remove()
            self._teacher_hooks.clear()

    @staticmethod
    def _clear_feature_hooks(module: nn.Module) -> None:
        """Remove any FeatureHook instances from a module's forward hooks."""
        for handle_id, hook in list(module._forward_hooks.items()):
            if isinstance(hook, FeatureHook):
                del module._forward_hooks[handle_id]

    def _register_feature_hooks(self) -> None:
        """Register feature-capture hooks, removing stale FeatureHook instances first."""
        self._remove_feature_hooks()
        for i, (s, t) in enumerate(zip(self.feats_idx, self.teacher_feats_idx)):  # features stored by level i
            self._clear_feature_hooks(self.student_model.model[s])
            self._student_hooks.append(
                self.student_model.model[s].register_forward_hook(FeatureHook(self._student_feats, i))
            )
            if self.teacher_model is not None:
                t = dict(self.teacher_model.named_modules())[t] if isinstance(t, str) else self.teacher_model.model[t]
                self._clear_feature_hooks(t)
                self._teacher_hooks.append(t.register_forward_hook(FeatureHook(self._teacher_feats, i)))

    @staticmethod
    def get_distill_layers(model: nn.Module) -> list[int]:
        """Auto-detect distillation feature layers from the model's Detect head.

        Returns the Detect head's input layer indices plus the head layer index itself.
        E.g. YOLO26 -> [16, 19, 22, 23], YOLOv8 -> [15, 18, 21, 22].

        Args:
            model (nn.Module): Model whose `model` layers contain a Detect head.

        Returns:
            (list[int]): Detect head input layer indices followed by the head layer index.

        Raises:
            ValueError: If the model has no Detect head.
        """
        for m in model.model:
            if isinstance(m, Detect):
                return [*list(m.f), m.i]
        raise ValueError("No Detect head found in model")

    @staticmethod
    def load_enhancer(file: str | Path) -> tuple[nn.Module, dict]:
        """Build an image enhancement teacher (e.g. Retinexformer) from a YAML file.

        The YAML defines `type` (import path of the model class), `args` (constructor arguments), `weights` (state dict
        file, raw or under a BasicSR `params`/`params_ema` or `state_dict` key), `layers` (`[teacher module name,
        student layer index, optional loss weight]` entries), and optionally `imgsz` (teacher input size, omit to feed
        the student batch as is) and `darkness_weight` (`darkness` or `residual`, needs a student LCE).

        Args:
            file (str | Path): Teacher YAML file.

        Returns:
            model (nn.Module): Teacher model with loaded weights.
            cfg (dict): Loaded YAML configuration.
        """
        cfg = YAML.load(check_yaml(file))
        module, _, name = cfg["type"].rpartition(".")
        model = getattr(importlib.import_module(module), name)(**cfg.get("args", {}))
        state = torch_load(cfg["weights"], map_location="cpu")
        for k in ("params", "params_ema", "state_dict"):
            if k in state:
                state = state[k]
                break
        model.load_state_dict(state)
        return model, cfg

    def _teacher_forward(self, img: torch.Tensor):
        """Run the frozen teacher so its hooks capture features, resizing the input to `teacher_imgsz` if set.

        Args:
            img (torch.Tensor): Image batch in [0, 1].

        Returns:
            (Any): Teacher output, the enhanced image for enhancement teachers.
        """
        if self.teacher_imgsz:
            img = F.interpolate(
                img, size=(self.teacher_imgsz, self.teacher_imgsz), mode="bilinear", align_corners=False
            )
        with torch.no_grad():
            return self.teacher_model(img)

    def _freeze_teacher(self):
        """Keep teacher fixed for distillation."""
        if self.teacher_model is None:
            return
        self.teacher_model.eval()
        for v in self.teacher_model.parameters():
            if v.requires_grad:
                v.requires_grad = False

    def train(self, mode: bool = True):
        """Set model train mode while keeping teacher frozen in eval mode."""
        super().train(mode)
        self._freeze_teacher()
        return self

    def forward(self, x, *args, **kwargs):
        """Run the student model, or compute the combined loss when given a training batch.

        Args:
            x (torch.Tensor | dict): Input image tensor, or a batch dict with images and labels for loss computation.
            *args (Any): Additional positional arguments passed to `loss()` or the student `predict()`.
            **kwargs (Any): Additional keyword arguments passed to `loss()` or the student `predict()`.

        Returns:
            (Any): Loss tuple if x is a dict, otherwise student model predictions.
        """
        if isinstance(x, dict):  # for cases of training and validating while training.
            return self.loss(x, *args, **kwargs)
        return self.student_model.predict(x, *args, **kwargs)

    def fuse(self, verbose: bool = True, imgsz: int | list[int] = 640):
        """Fuse and return the student model, dropping the training-only distillation wrapper.

        Args:
            verbose (bool): Whether to print model information after fusion.
            imgsz (int | list[int]): Input image size used for FLOPs calculation.

        Returns:
            (nn.Module): The fused student model.
        """
        self._remove_feature_hooks()
        return self.student_model.fuse(verbose=verbose, imgsz=imgsz)

    def loss(self, batch, preds=None):
        """Compute combined detection and distillation loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Student predictions, used only in validation mode.

        Returns:
            loss (torch.Tensor): Student loss with the distillation loss appended.
            loss_items (dict[str, torch.Tensor]): Detached loss components, including `dis_loss`.
        """
        loss_distill = torch.zeros(1, device=batch["img"].device)
        if not self.training:  # for loss calculation during validation while training
            if preds is None:
                preds = self.student_model(batch["img"])
            regular_loss, loss_items = self.student_model.loss(batch, preds)
            loss_items["dis_loss"] = loss_distill.detach()
            if self.lce is not None:
                loss_items["lce_loss"] = torch.zeros((), device=batch["img"].device)  # keeps train/val keys aligned
            return torch.cat([regular_loss, loss_distill]), loss_items

        # Clear feature dicts before forward passes
        self._teacher_feats.clear()
        self._student_feats.clear()

        teacher_out = self._teacher_forward(batch["img"])  # hooks capture teacher features
        preds = self.student_model(batch["img"])  # hooks capture student features

        regular_loss, loss_items = self.student_model.loss(batch, preds)
        n = len(self.feats_idx) - 1  # neck levels; level n is the Detect head
        if isinstance(self.projector[0], DiffKD):
            weight = cond = None
            if self.darkness_weight or self.light_condition:
                lce = self.lce if self.lce is not None else self.student_model.model[0].lce
                if self.lce is not None:  # training-only LCE: run it on the input and fit it to the luminance
                    lce.illumination = lce(batch["img"])
                    loss_lce = lce.loss(batch["img"])
                l_low = lce.illumination.detach()
                with torch.no_grad():  # illumination of the teacher-enhanced image
                    l_enh = F.interpolate(lce(teacher_out), size=l_low.shape[2:], mode="bilinear")
                if self.light_condition:
                    cond = fuse_light_conditions(l_low, l_enh, self.light_condition)
                if self.darkness_weight:
                    weight = 1 - l_low if self.darkness_weight == "darkness" else fuse_light_conditions(l_low, l_enh)
            for i in range(len(self.projector)):
                student_feat = self.decouple_outputs(self._student_feats[i])
                teacher_feat = self.decouple_outputs(self._teacher_feats[i])
                if teacher_feat.shape[2:] != student_feat.shape[2:]:  # enhancement teachers have their own grids
                    teacher_feat = F.adaptive_avg_pool2d(teacher_feat, student_feat.shape[2:])
                w = None
                if weight is not None:
                    w = F.adaptive_avg_pool2d(weight.float(), student_feat.shape[2:])
                    w = w / (w.mean() + 1e-6)  # mean weight 1 keeps the loss scale
                loss_distill += (
                    self.projector[i](student_feat, teacher_feat, w, cond) * self.layer_weights[i] * self.dis
                )
            loss_items["dis_loss"] = loss_distill.detach()
            loss = torch.cat([regular_loss, loss_distill * batch["img"].shape[0]])
            if self.lce is not None:
                loss_items["lce_loss"] = loss_lce.detach()
                loss = torch.cat([loss, (loss_lce * batch["img"].shape[0]).view(1)])  # batch-summed like the task loss
            return loss, loss_items

        teacher_head_feat = self._teacher_feats[n]
        teacher_scores = (
            self.decouple_outputs(teacher_head_feat, branch="one2many")["scores"]
            + self.decouple_outputs(teacher_head_feat, branch="one2one")["scores"]
        ) / 2
        # neck feature sizes vary per batch (e.g. multi_scale), so split scores by the live teacher feats
        neck_feats = [self._teacher_feats[i] for i in range(n)]
        parts = torch.split(teacher_scores, [f.shape[-2] * f.shape[-1] for f in neck_feats], dim=-1)
        teacher_scores = tuple(p.sigmoid().max(dim=1, keepdim=True).values for p in parts)
        for i in range(n):
            teacher_feat = self.decouple_outputs(self._teacher_feats[i])
            student_feat = self.projector[i](self.decouple_outputs(self._student_feats[i]))
            loss_distill += (
                self.loss_sl2(student_feat, teacher_feat, feat_idx=i, teacher_scores=teacher_scores) * self.dis
            )

        loss_items["dis_loss"] = loss_distill.detach()
        loss_distill = loss_distill * batch["img"].shape[0]
        return torch.cat([regular_loss, loss_distill]), loss_items

    def loss_sl2(
        self, student_feat: torch.Tensor, teacher_feat: torch.Tensor, feat_idx: int, teacher_scores: tuple
    ) -> torch.Tensor:
        """Compute score-weighted L2 distillation loss for a feature pair.

        Args:
            student_feat (torch.Tensor): Student feature tensor of shape (N, C, H, W).
            teacher_feat (torch.Tensor): Teacher feature tensor of shape (N, C, H, W).
            feat_idx (int): Index of the feature level for selecting teacher scores.
            teacher_scores (tuple): Tuple of score tensors for each feature level.

        Returns:
            (torch.Tensor): The computed score-weighted L2 loss.
        """
        teacher_score = teacher_scores[feat_idx]
        n, c = student_feat.shape[:2]
        student_feat = student_feat.view(n, c, -1)
        teacher_feat = teacher_feat.view(n, c, -1)
        mse = F.mse_loss(student_feat, teacher_feat, reduction="none")
        weighted_mse = (mse * teacher_score).sum() / (teacher_score.sum() * c + 1e-9)
        return weighted_mse

    @property
    def criterion(self):
        """Get the criterion from the student model."""
        return self.student_model.criterion

    @criterion.setter
    def criterion(self, value) -> None:
        """Set value for student criterion."""
        self.student_model.criterion = value

    def init_criterion(self):
        """Initialize the loss criterion via the student model."""
        return self.student_model.init_criterion()

    @property
    def end2end(self):
        """Expose student end-to-end mode for validator/predictor control."""
        return getattr(self.student_model, "end2end", False)

    @end2end.setter
    def end2end(self, value):
        """Forward end-to-end mode update to the student model."""
        self.student_model.end2end = value

    def set_head_attr(self, **kwargs):
        """Forward head-attribute updates (e.g. max_det, agnostic_nms, end2end) to the student model."""
        self.student_model.set_head_attr(**kwargs)

    def decouple_outputs(self, preds, branch: str = "one2one"):
        """Decouple outputs for teacher/student models.

        This method handles different output formats from YOLO models, including
        tuple outputs (train/val mode), dict outputs with branches (one2one/one2many),
        and direct tensor outputs.

        Args:
            preds (torch.Tensor | tuple | dict): Model predictions in various formats.
            branch (str): Which branch to extract from dict outputs ("one2one" or "one2many").

        Returns:
            (torch.Tensor | dict): The decoupled predictions.
        """
        if isinstance(preds, tuple):  # decouple for val mode
            preds = preds[1]
        if isinstance(preds, dict) and branch in preds:
            preds = preds[branch]
        return preds
