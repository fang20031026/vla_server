import inspect
import time
import torch
import numpy as np
from transformers.trainer import logger, Trainer, _is_peft_model, MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from torch.utils.data import DataLoader
from collections import defaultdict
from typing import Optional, List, Any, Union
from transformers.integrations.deepspeed import deepspeed_init
from transformers.trainer_pt_utils import (
    EvalLoopContainer,
    find_batch_size,
)
from transformers.trainer_utils import (
    EvalLoopOutput,
    denumpify_detensorize,
    has_length,
    SaveStrategy,
)
from transformers.utils import (
    is_torch_xla_available,
)

registry: dict[str, type] = {}

def register_processor(name: str):
    def decorator(cls):
        if name in registry:
            raise ValueError(f"Processor {name} already registered")
        registry[name] = cls
        return cls
    return decorator

def create_processor(model_type: str, **kwargs):
    try:
        processor_cls = registry[model_type]
    except KeyError:
        raise ValueError(
            f"Processor {model_type} not registered, available options: {list(registry)}"
        ) from None

    signature = inspect.signature(processor_cls.__init__)
    bound = signature.bind_partial(None, **kwargs)
    bound.apply_defaults()
    init_arguments = {
        name: value
        for name, value in bound.arguments.items()
        if name not in {"self", "args", "kwargs"}
    }

    processor = processor_cls(**kwargs)

    def _is_simple(value):
        return isinstance(value, (str, int, float, bool, type(None)))

    def _sanitize(value):
        if _is_simple(value):
            return value
        if isinstance(value, dict):
            return {k: _sanitize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_sanitize(v) for v in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        return str(value)

    collected_args = {}
    for name, default_value in init_arguments.items():
        provided = name in kwargs
        attr_value = getattr(processor, name, default_value)
        serialized = _sanitize(attr_value)

        if (
            not provided
            and not _is_simple(attr_value)
            and isinstance(serialized, str)
            and not isinstance(attr_value, str)
        ):
            serialized = _sanitize(default_value)

        collected_args[name] = serialized

    processor._init_args = collected_args
    return processor

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

class VlaTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_dict = defaultdict(float)

    def train(self, *args, **kwargs):
        super().train(*args, **kwargs)

    def evaluate(self, *args, **kwargs):
        super().evaluate(*args, **kwargs)

    # def compute_loss(
    #     self,
    #     model: torch.nn.Module,
    #     inputs: dict[str, Union[torch.Tensor, Any]],
    #     return_outputs: bool = False,
    #     num_items_in_batch: Optional[torch.Tensor] = None,
    # ):
    #     """
    #     How the loss is computed by Trainer. By default, all models return the loss in the first element.
    #     Args:
    #         model (`nn.Module`):
    #             The model to compute the loss for.
    #         inputs (`dict[str, Union[torch.Tensor, Any]]`):
    #             The input data for the model.
    #         return_outputs (`bool`, *optional*, defaults to `False`):
    #             Whether to return the model outputs along with the loss.
    #         num_items_in_batch (Optional[torch.Tensor], *optional*):
    #             The number of items in the batch. If num_items_in_batch is not passed,
    #     Returns:
    #         The loss of the model along with its output if return_outputs was set to True
    #     Subclass and override for custom behavior. If you are not using `num_items_in_batch` when computing your loss,
    #     make sure to overwrite `self.model_accepts_loss_kwargs` to `False`. Otherwise, the loss calculationg might be slightly inacurate when performing gradient accumulation.
    #     """
    #     if (self.label_smoother is not None or self.compute_loss_func is not None) and "labels" in inputs:
    #         labels = inputs.pop("labels")
    #     else:
    #         labels = None
    #     if self.model_accepts_loss_kwargs:
    #         loss_kwargs = {}
    #         if num_items_in_batch is not None:
    #             loss_kwargs["num_items_in_batch"] = num_items_in_batch
    #         inputs = {**inputs, **loss_kwargs}
    #     outputs = model(**inputs)
    #     # Save past state if it exists
    #     # TODO: this needs to be fixed and made cleaner later.
    #     if self.args.past_index >= 0:
    #         self._past = outputs[self.args.past_index]
    #     if labels is not None:
    #         unwrapped_model = self.accelerator.unwrap_model(model)
    #         if _is_peft_model(unwrapped_model):
    #             model_name = unwrapped_model.base_model.model._get_name()
    #         else:
    #             model_name = unwrapped_model._get_name()
    #         # User-defined compute_loss function
    #         if self.compute_loss_func is not None:
    #             loss = self.compute_loss_func(outputs, labels, num_items_in_batch=num_items_in_batch)
    #         elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
    #             loss = self.label_smoother(outputs, labels, shift_labels=True)
    #         else:
    #             loss = self.label_smoother(outputs, labels)
    #     else:
    #         if isinstance(outputs, dict) and "loss" not in outputs:
    #             raise ValueError(
    #                 "The model did not return a loss from the inputs, only the following keys: "
    #                 f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
    #             )
    #         # We don't use .loss here since the model may return tuples instead of ModelOutput.
    #         loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
    #     if (
    #         self.args.average_tokens_across_devices
    #         and (self.model_accepts_loss_kwargs or self.compute_loss_func)
    #         and num_items_in_batch is not None
    #     ):
    #         loss *= self.accelerator.num_processes
    #     # 加入了loss的callback
    #     if isinstance(outputs, dict):
    #         for r_loss, value in outputs.items():
    #             if r_loss != "loss":
    #                 self.loss_dict[r_loss] += value.item() if isinstance(value, torch.Tensor) else value
    #     return (loss, outputs) if return_outputs else loss

    # def _maybe_log_save_evaluate(
    #         self, tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval, start_time, learning_rate=None
    #     ):
    #         if self.control.should_log and self.state.global_step > self._globalstep_last_logged:
    #             if is_torch_xla_available():
    #                 xm.mark_step()
    #             logs: dict[str, float] = {}
    #             # all_gather + mean() to get average loss over all processes
    #             tr_loss_scalar = self._nested_gather(tr_loss).mean().item()
    #             # reset tr_loss to zero
    #             tr_loss -= tr_loss
    #             logs["loss"] = round(tr_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
    #             # 加入对新的loss的输出
    #             for l_name, l_value in self.loss_dict.items():
    #                 logs[l_name] = round(l_value / (self.state.global_step - self._globalstep_last_logged), 4)
    #                 self.loss_dict[l_name] -= self.loss_dict[l_name]
    #             if grad_norm is not None:
    #                 logs["grad_norm"] = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
    #             if learning_rate is not None:
    #                 logs["learning_rate"] = learning_rate
    #             else:
    #                 logs["learning_rate"] = self._get_learning_rate()
    #             self._total_loss_scalar += tr_loss_scalar
    #             self._globalstep_last_logged = self.state.global_step
    #             self.store_flos()
    #             self.log(logs, start_time)
    #         metrics = None
    #         if self.control.should_evaluate:
    #             metrics = self._evaluate(trial, ignore_keys_for_eval)
    #             is_new_best_metric = self._determine_best_metric(metrics=metrics, trial=trial)
    #             if self.args.save_strategy == SaveStrategy.BEST:
    #                 self.control.should_save = is_new_best_metric
    #         if self.control.should_save:
    #             self._save_checkpoint(model, trial)
    #             self.control = self.callback_handler.on_save(self.args, self.state, self.control)

    def evaluation_loop(
        self,
        dataloader: DataLoader,
        description: str,
        prediction_loss_only: Optional[bool] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> EvalLoopOutput:
        """
        Prediction/evaluation loop, shared by `Trainer.evaluate()` and `Trainer.predict()`.

        """
        args = self.args

        # if eval is called w/o train, handle model prep here
        if self.is_deepspeed_enabled and self.deepspeed is None:
            _, _ = deepspeed_init(self, num_training_steps=0, inference=True)

        model = self._wrap_model(self.model, training=False, dataloader=dataloader)

        if len(self.accelerator._models) == 0 and model is self.model:
            start_time = time.time()
            model = (
                self.accelerator.prepare(model)
                if self.is_deepspeed_enabled or (self.is_fsdp_enabled and self.accelerator.mixed_precision != "fp8")
                else self.accelerator.prepare_model(model, evaluation_mode=True)
            )
            self.model_preparation_time = round(time.time() - start_time, 4)

            if self.is_fsdp_enabled:
                self.model = model

            # for the rest of this function `model` is the outside model, whether it was wrapped or not
            if model is not self.model:
                self.model_wrapped = model

            # backward compatibility
            if self.is_deepspeed_enabled:
                self.deepspeed = self.model_wrapped

        # if full fp16 or bf16 eval is wanted and this ``evaluation`` or ``predict`` isn't called
        # while ``train`` is running, cast it to the right dtype first and then put on device
        if not self.is_in_train:
            if args.fp16_full_eval:
                model = model.to(dtype=torch.float16, device=args.device)
            elif args.bf16_full_eval:
                model = model.to(dtype=torch.bfloat16, device=args.device)

        batch_size = self.args.eval_batch_size

        logger.info(f"\n***** Running {description} *****")
        if has_length(dataloader):
            logger.info(f"  Num examples = {self.num_examples(dataloader)}")
        else:
            logger.info("  Num examples: Unknown")
        logger.info(f"  Batch size = {batch_size}")

        model.eval()
        if hasattr(self.optimizer, "eval") and callable(self.optimizer.eval):
            self.optimizer.eval()

        self.callback_handler.eval_dataloader = dataloader

        if args.past_index >= 0:
            self._past = None

        # Initialize containers
        containers = {
            "action_valid_rate": EvalLoopContainer(args.eval_do_concat_batches, padding_index=-100),
            "action_mse_error": EvalLoopContainer(args.eval_do_concat_batches, padding_index=-100),
            "action_mse_error_pos": EvalLoopContainer(args.eval_do_concat_batches, padding_index=-100),
            "action_geodesic_error_rot": EvalLoopContainer(args.eval_do_concat_batches, padding_index=-100),
            "action_mse_error_width": EvalLoopContainer(args.eval_do_concat_batches, padding_index=-100),
        }

        metrics = None

        # Will be useful when we have an iterable dataset so don't know its length.
        observed_num_examples = 0

        # Main evaluation loop
        for step, inputs in enumerate(dataloader):
            if step >= self.num_eval_batches:
                break

            # Update the observed num examples
            observed_batch_size = find_batch_size(inputs)
            if observed_batch_size is not None:
                observed_num_examples += observed_batch_size
                # For batch samplers, batch_size is not known by the dataloader in advance.
                if batch_size is None:
                    batch_size = observed_batch_size

            inputs = self._prepare_inputs(inputs)
            with torch.no_grad():
                metrics_per_step = self.compute_metrics(
                    model=model, examples=inputs
                )

            if is_torch_xla_available():
                xm.mark_step()

            for key, value in metrics_per_step.items():
                # Update containers
                gathered_values = self.gather_function(value.repeat(batch_size))
                containers[key].add(gathered_values.detach())

            # Gather all tensors and put them back on the CPU if we have done enough accumulation steps.
            if args.eval_accumulation_steps is not None and (step + 1) % args.eval_accumulation_steps == 0:
                for key in containers:
                    containers[key].to_cpu_and_numpy()

                del metrics_per_step
                torch.cuda.empty_cache()

        # After all calls to `.gather_function`, reset to `gather_for_metrics`:
        self.gather_function = self.accelerator.gather_for_metrics
        if args.past_index and hasattr(self, "_past"):
            # Clean the state at the end of the evaluation loop
            delattr(self, "_past")

        # Gather all remaining tensors and put them back on the CPU
        for key in containers:
            containers[key] = containers[key].get_arrays()

        # FIXME(lingxuan): it's not right for there may be invalid prediction
        # but there's almost no invalid prediction even during the early phase of training
        # so we do not consider it for now
        num_samples = observed_num_examples

        metrics = {}

        # To be JSON-serializable, we need to remove numpy types or zero-d tensors
        metrics = denumpify_detensorize(metrics)

        for metric_key, value in containers.items():
            if isinstance(value, list) and value:
                metrics[f"{metric_key_prefix}_{metric_key}"] = np.concatenate(value).mean().item()
            elif isinstance(value, np.ndarray):
                metrics[f"{metric_key_prefix}_{metric_key}"] = value.mean().item()

        if hasattr(self, "jit_compilation_time" ):
            metrics[f"{metric_key_prefix}_jit_compilation_time"] = self.jit_compilation_time
        if hasattr(self, "model_preparation_time"):
            metrics[f"{metric_key_prefix}_model_preparation_time"] = self.model_preparation_time

        # Prefix all keys with metric_key_prefix + '_'
        for key in list(metrics.keys()):
            if not key.startswith(f"{metric_key_prefix}_"):
                metrics[f"{metric_key_prefix}_{key}"] = metrics.pop(key)

        return EvalLoopOutput(predictions=None, label_ids=None, metrics=metrics, num_samples=num_samples)
