# SPDX-License-Identifier: Apache-2.0
import time
import traceback
from abc import ABC, abstractmethod

import torch

import fastvideo.envs as envs
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.lazy_module import LazyModule
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.validators import VerificationResult

logger = init_logger(__name__)


class StageVerificationError(Exception):
    """Exception raised when stage verification fails."""


class PipelineStage(ABC):
    """Abstract base class for all pipeline stages: one discrete step of the diffusion process."""
    performance_component_metric: str | None = None
    # Deferred modules this stage is the last user of, installed by the
    # pipeline under ``lazy_module_load``. Released once __call__ returns.
    # Living here rather than in the pipeline's stage loop means a pipeline
    # that overrides forward still frees, since __call__ is the one entry
    # point subclasses are told not to override.
    _lazy_modules_to_release: tuple[LazyModule, ...] = ()

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        """Verify the input for the stage. Subclasses add checks to the result; the default verifies nothing."""
        return VerificationResult()

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        """Verify the output for the stage. Subclasses add checks to the result; the default verifies nothing."""
        return VerificationResult()

    def _run_verification(self, verification_result: VerificationResult, stage_name: str,
                          verification_type: str) -> None:
        """Raise StageVerificationError if any check failed; ``verification_type`` is "input" or "output"."""
        if verification_result.is_valid():
            return
        failed_fields = verification_result.get_failed_fields()
        if failed_fields:
            detailed_summary = verification_result.get_failure_summary()
            raise StageVerificationError(f"{verification_type.capitalize()} verification failed for {stage_name}: "
                                         f"Failed fields: {', '.join(failed_fields)}\n"
                                         f"Details: {detailed_summary}")

    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def set_logging(self, enable: bool):
        self._enable_logging = enable

    def __call__(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        """Run the stage with optional verification and logging. Should not be overridden by subclasses."""
        stage_class_name = self.__class__.__name__
        stage_key = getattr(self, "_pipeline_stage_name", stage_class_name)
        stage_name = f"{stage_key}|{stage_class_name}"
        enable_verification = getattr(fastvideo_args, 'enable_stage_verification', False)

        if enable_verification:
            try:
                self._run_verification(self.verify_input(batch, fastvideo_args), stage_name, "input")
            except Exception as e:
                logger.error("Input verification failed for %s: %s", stage_name, str(e))
                raise

        # One BaseException net: KeyboardInterrupt inside verify_output must
        # still free this stage's deferred modules (OOM is already an Exception).
        try:
            result = self._execute(batch, fastvideo_args, stage_key, stage_class_name, stage_name)
            if enable_verification:
                try:
                    self._run_verification(self.verify_output(result, fastvideo_args), stage_name, "output")
                except Exception as e:
                    logger.error("Output verification failed for %s: %s", stage_name, str(e))
                    raise
        except BaseException:
            self._release_deferred_modules(stage_name)
            raise

        self._release_deferred_modules(stage_name)
        return result

    def _execute(
        self,
        batch: ForwardBatch,
        fastvideo_args: FastVideoArgs,
        stage_key: str,
        stage_class_name: str,
        stage_name: str,
    ) -> ForwardBatch:
        """Run forward, with the optional timing and logging wrapper."""
        if not envs.FASTVIDEO_STAGE_LOGGING.get():
            return self.forward(batch, fastvideo_args)

        logger.info("[%s] Starting execution", stage_name)
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        try:
            result = self.forward(batch, fastvideo_args)
            torch.cuda.synchronize()
            execution_time = time.perf_counter() - start_time
            logger.info("[%s] Execution completed in %s ms", stage_name, execution_time * 1000)
            if torch.cuda.is_available():
                gib = 1024**3
                logger.info("[%s] Memory peak_allocated=%.2f GiB reserved=%.2f GiB resident_after=%.2f GiB", stage_name,
                            torch.cuda.max_memory_allocated() / gib,
                            torch.cuda.memory_reserved() / gib,
                            torch.cuda.memory_allocated() / gib)
                batch.logging_info.add_stage_metric(stage_key, "peak_allocated_mb",
                                                    torch.cuda.max_memory_allocated() / 1024**2)
                batch.logging_info.add_stage_metric(stage_key, "peak_reserved_mb",
                                                    torch.cuda.max_memory_reserved() / 1024**2)
                torch.cuda.reset_peak_memory_stats()
            batch.logging_info.add_stage_execution_time(stage_key, execution_time)
            batch.logging_info.add_stage_metric(stage_key, "stage_class", stage_class_name)
            component_metric = self.performance_component_metric
            if component_metric is not None:
                batch.logging_info.add_stage_metric(stage_key, "component_metric", component_metric)
        except Exception as e:
            torch.cuda.synchronize()
            execution_time = time.perf_counter() - start_time
            logger.error("[%s] Error during execution after %s ms: %s", stage_name, execution_time * 1000, e)
            logger.error("[%s] Traceback: %s", stage_name, traceback.format_exc())
            raise
        return result

    def _release_deferred_modules(self, stage_name: str) -> None:
        """Free the deferred components this stage is the last user of.

        Called on the way out whether or not the stage succeeded. A stage that
        raises after materializing a multi-gigabyte component would otherwise
        keep it for the life of the generator, and the retry that a
        memory-constrained caller is most likely to attempt would start from a
        worse position than the request that just failed.
        """
        for lazy_module in self._lazy_modules_to_release:
            try:
                lazy_module.release()
            except Exception:
                # Never let cleanup replace the exception being propagated.
                logger.exception("Failed to release deferred module after %s", stage_name)

    @abstractmethod
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        """The stage's processing; returns the updated batch."""
        raise NotImplementedError
