import os
import json
import shutil
import torch
import logging
from pathlib import Path
import numpy as np
from transformers import (
    TrainerCallback, 
    ProgressCallback,
    TrainingArguments,
    TrainerState,
    TrainerControl,
    PreTrainedModel,
)

from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from transformers.trainer import logger

class LoggingProgressCallback(ProgressCallback):
    def __init__(self, logger=None, max_str_len: int = 100, decimals: int = 4):
        super().__init__(max_str_len=max_str_len)
        self.logger = logger or logging.getLogger("transformers.progress")
        self.decimals = decimals

    def _format_logs(self, logs: dict) -> dict:
        formatted = {}
        for k, v in logs.items():
            if isinstance(v, float):
                if k == "learning_rate":
                    formatted[k] = format(v, f".{self.decimals}e")
                else:
                    formatted[k] = format(v, f".{self.decimals}f")
            elif isinstance(v, dict):
                # Recursively format nested dictionaries (e.g., extra_metrics)
                formatted[k] = self._format_logs(v)
            else:
                formatted[k] = v
        return formatted

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and self.training_bar is not None:
            # make a shallow copy of logs so we can mutate the fields copied
            # but avoid doing any value pickling.
            shallow_logs = {}
            for k, v in logs.items():
                if isinstance(v, str) and len(v) > self.max_str_len:
                    shallow_logs[k] = (
                        f"[String too long to display, length: {len(v)} > {self.max_str_len}. "
                        "Consider increasing `max_str_len` if needed.]"
                    )
                else:
                    shallow_logs[k] = v
            _ = shallow_logs.pop("total_flos", None)
            # round numbers so that it looks better in console
            if "epoch" in shallow_logs:
                shallow_logs["epoch"] = round(shallow_logs["epoch"], 2)

            if hasattr(state, 'global_step'):
                shallow_logs["step"] = state.global_step

            self.logger.info(json.dumps(self._format_logs(shallow_logs), ensure_ascii=False))


class ExtraInfoSaveCallback(TrainerCallback):
    """using for saving extra information to checkpoint"""
    
    def __init__(
        self,
        data_args=None,
        processor_args=None,
        ):
        self.data_args = data_args
        self.processor_args = processor_args

    def on_save(self, args, state, control, **kwargs):
        if state.global_step % args.save_steps == 0:
            self._save_extra_data(args, state)
    
    def on_train_end(self, args, state, control, **kwargs):
        self._save_extra_data(args, state)
    
    def _save_extra_data(self, args, state):
        """save extra data to checkpoint"""
        
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
        output_dir = os.path.join(args.output_dir, checkpoint_folder, 'extra_args')

        os.makedirs(output_dir, exist_ok=True)

        save_data = {
            'data_args': self._serialize_args(self.data_args),
            'processor_args': self._serialize_args(self.processor_args),
        }
        save_path = os.path.join(output_dir, 'config.json')
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)

        logging.info(f"extra data saved in {save_path}")

        # copy assets to checkpoint
        processor_args_dict = self._serialize_args(self.processor_args)
        if not processor_args_dict or 'normalization_base_path' not in processor_args_dict:
            logging.warning("normalization_base_path not found in processor args, skipping normalization stats copy")
            return

        normalization_base_path = processor_args_dict['normalization_base_path']

        if not os.path.exists(normalization_base_path):
            logging.warning(f"normalization_base_path not found: {normalization_base_path}")
            return

        normalization_dir = os.path.join(output_dir, 'assets')
        os.makedirs(normalization_dir, exist_ok=True)

        self._copy_directory_contents(normalization_base_path, normalization_dir)
        logging.info(f"normalization stats copied in {normalization_dir}")

    def _copy_directory_contents(self, src_dir, dst_dir):
        """recursively copy directory contents"""
        try:
            for item in os.listdir(src_dir):
                src_path = os.path.join(src_dir, item)
                dst_path = os.path.join(dst_dir, item)
                
                if os.path.isdir(src_path):
                    # if directory, recursively copy
                    shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
                else:
                    # if file, copy directly
                    shutil.copy2(src_path, dst_path)
        except Exception as e:
            logging.error(f"error copying directory contents: {e}")
    
    def _serialize_args(self, extra_args):
        """serialize extra_args object"""
        if extra_args is None:
            return None
        if isinstance(extra_args, (str, int, float, bool)):
            return extra_args
        if isinstance(extra_args, dict):
            return {k: self._serialize_args(v) for k, v in extra_args.items()}
        if isinstance(extra_args, (list, tuple)):
            return [self._serialize_args(v) for v in extra_args]
        if isinstance(extra_args, np.ndarray):
            return extra_args.tolist()
        if isinstance(extra_args, torch.Tensor):
            return extra_args.detach().cpu().tolist()
        if hasattr(extra_args, "to_dict"):
            return self._serialize_args(extra_args.to_dict())
        if hasattr(extra_args, "__dict__"):
            return self._serialize_args(vars(extra_args))
        return str(extra_args)

class BEMACallback(TrainerCallback):
    # docstyle-ignore
    r"""
    A [`~transformers.TrainerCallback`] that implements [BEMA](https://huggingface.co/papers/2508.00180)
    (Bias-Corrected Exponential Moving Average) by [Adam Block](https://huggingface.co/abblock) and [Cyril
    Zhang](https://huggingface.co/cyrilzhang). Code from https://github.com/abblock/bema under MIT license.

    BEMA computes model weights that scale like:

    $$
    \theta_t' = \alpha_t \cdot (\theta_t - \theta_0) + \text{EMA}_t
    $$

    where  \\( \theta_t \\) is the current model weights,  \\( \theta_0 \\) is a snapshot of the model weights at the
    first `update_after` step,  \\( \text{EMA}_t  \\) is the exponential moving average of the model weights, and
     \\( \alpha_t \\) is a scaling factor that decays with the number of steps  \\( t \\) as

    $$
    \alpha_t = (\rho + \gamma \cdot t)^{-\eta}.
    $$

    The EMA is computed as:

    $$
    \text{EMA}_t = (1 - \beta_t) \cdot \text{EMA}_{t-1} + \beta_t \cdot \theta_t
    $$

    where  \\( \beta_t \\) is a decay factor that decays with the number of steps  \\( t \\) as

    $$
    \beta_t = (\rho + \gamma \cdot t)^{-\kappa}.
    $$

    Args:
        update_freq (`int`, *optional*, defaults to `400`):
            Update the BEMA weights every X steps. Denoted this as  \\( \phi \\) in the paper.
        ema_power (`float`, *optional*, defaults to `0.5`):
            Power for the EMA decay factor. Denoted  \\( \kappa \\) in the paper. To disable EMA, set this to `0.0`.
        bias_power (`float`, *optional*, defaults to `0.2`):
            Power for the BEMA scaling factor. Denoted  \\( \eta \\) in the paper. To disable BEMA, set this to `0.0`.
        lag (`int`, *optional*, defaults to `10`):
            Initial offset in the weight decay schedule that controls early-stage smoothness by acting as a virtual
            starting age for the updates. Denoted as  \\( \rho \\) in the paper.
        update_after (`int`, *optional*, defaults to `0`):
            Burn-in time before starting to update the BEMA weights. Denoted  \\( \tau \\) in the paper.
        multiplier (`float`, *optional*, defaults to `1.0`):
            Initial value for the EMA decay factor. Denoted as  \\( \gamma \\) in the paper.
        min_ema_multiplier (`float`, *optional*, defaults to `0.0`):
            Minimum value for the EMA decay factor.
        device (`str`, *optional*, defaults to `"cpu"`):
            Device to use for the BEMA buffers, e.g. `"cpu"` or `"cuda"`. Note that in most cases, this device SHOULD
            BE DIFFERENT from the device used for training in order to avoid OOM.

    Example:

    ```python

    trainer = Trainer(..., callbacks=[BEMACallback()])
    ```
    """

    def __init__(
        self,
        update_freq: int = 400,
        ema_power: float = 0.5,
        bias_power: float = 0.2,
        lag: int = 10,
        update_after: int = 0,
        multiplier: float = 1.0,
        min_ema_multiplier: float = 0.0,
        device: str = "cpu",
    ):
        # User-provided hyperparams
        self.update_freq = update_freq
        self.ema_power = ema_power
        self.bias_power = bias_power
        self.lag = lag
        self.update_after = update_after
        self.multiplier = multiplier
        self.min_ema_multiplier = min_ema_multiplier
        self.device = device

        # Internal state
        self.param_names = []  # references to training model param names
        self.thetat_params = []  # references to training model params
        self.theta0_params = []  # θ₀ buffers (on self.device)
        self.ema_params = []  # EMA buffers (on self.device)
        self.running_model = None  # a copy of the model to run BEMA on

    @staticmethod
    def _unwrap_model(model):
        """
        Helper function to unwrap model from various wrappers including DataParallel, DistributedDataParallel,
        DeepSpeed, and FSDP.
        """
        # Handle DeepSpeed
        if hasattr(model, "module") and hasattr(model, "engine"):
            # DeepSpeed engine
            return model.module

        # Handle FSDP
        if hasattr(model, "_fsdp_wrapped_module"):
            # FSDP wrapped model
            return model._fsdp_wrapped_module

        # Handle DataParallel/DistributedDataParallel
        if hasattr(model, "module"):
            return model.module

        return model

    @torch.no_grad()
    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, model: PreTrainedModel, **kwargs
    ):
        model = self._unwrap_model(model)

        # Create a new instance and load state_dict
        self.running_model = type(model)(model.config).to(self.device)
        self.running_model.load_state_dict(model.state_dict())
        self.running_model_names = [name for name, _ in self.running_model.named_parameters()]

        # Cache trainable parameters once in a fixed order
        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self.running_model_names:
                continue
            self.param_names.append(name)
            self.thetat_params.append(param)

            # Clone θ₀ and EMA on the same device as model
            theta0 = param.detach().clone().to(self.device)
            self.theta0_params.append(theta0)
            self.ema_params.append(theta0.clone())  # initialize EMA with θ₀

    def _ema_beta(self, step: int) -> float:
        """Compute the EMA decay factor βₜ = (ρ + γ·t)⁻ᵏᵃᵖᵖᵃ."""
        beta = (self.lag + self.multiplier * step) ** (-self.ema_power)
        return max(beta, self.min_ema_multiplier)

    def _bema_alpha(self, step: int) -> float:
        """Compute the BEMA scaling factor αₜ = (ρ + γ·t)⁻ᵉᵗᵃ."""
        return (self.lag + self.multiplier * step) ** (-self.bias_power)

    def _update_bema_weights(self, step: int):
        beta = self._ema_beta(step)
        alpha = self._bema_alpha(step)

        # Compute EMA + BEMA in-place and write directly to running_model
        for thetat, theta0, ema, run_param in zip(
            self.thetat_params, self.theta0_params, self.ema_params, self.running_model.parameters()
        ):
            thetat = thetat.detach().to(self.device)
            ema.mul_(1 - beta).add_(thetat, alpha=beta)  # EMA update: ema = (1 - beta) * ema + beta * θₜ
            run_param.copy_(ema + alpha * (thetat - theta0))  # BEMA update: run_param = ema + alpha * (θₜ - θ₀)

    @torch.no_grad()
    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, model: PreTrainedModel, **kwargs
    ):
        step = state.global_step

        # If we haven't reached the update_after step, skip the BEMA update
        if step < self.update_after:
            return

        # Snapshot θ₀ and EMA at first update
        if step == self.update_after:
            for thetat_param, theta0_param, ema_param in zip(self.thetat_params, self.theta0_params, self.ema_params):
                theta0_param.copy_(thetat_param)
                ema_param.copy_(thetat_param)

        # Update BEMA weights every `update_freq` steps
        elif (step - self.update_after) % self.update_freq == 0:
            self._update_bema_weights(step)
            logger.info(f"Updated BEMA weights at step {step}")

    @torch.no_grad()
    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if state.is_world_process_zero:
            save_directory = f"{args.output_dir}/bema"
            self.running_model.save_pretrained(save_directory)
            logger.info(f"Saved BEMA model to {save_directory}")