# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import time
from functools import partial
from typing import Optional

import numpy as np
import os
import json
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.distributed.tensor import DTensor
from torch.multiprocessing.reductions import reduce_tensor

import rlinf.algorithms  # noqa: F401
from rlinf.algorithms.registry import calculate_adv_and_returns, policy_loss
from rlinf.algorithms.utils import (
    kl_penalty,
)
from rlinf.config import SupportedModel, torch_dtype_from_precision
from rlinf.data.embodied_io_struct import Trajectory, convert_trajectories_to_batch
from rlinf.data.io_struct import BatchResizingIterator, RolloutResult
from rlinf.data.lerobot_paths import resolve_lerobot_repo_id
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.hybrid_engines.fsdp.utils import (
    pack_fsdp_input,
    prepare_pack_fsdp,
    unpack_fsdp_logprobs,
    unpack_sequences,
)
from rlinf.hybrid_engines.weight_syncer import WeightSyncer
from rlinf.models import get_model
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.scheduler import Channel, Cluster, Worker
from rlinf.utils.data_iter_utils import (
    get_iterator_k_split,
    get_reverse_idx,
    get_seqlen_balanced_partitions,
    split_dynamic_batch_size,
)
from rlinf.utils.distributed import (
    RolloutDataBalance,
    all_reduce_dict,
    all_reduce_int,
    masked_normalization,
)
from rlinf.utils.distributed import (
    compute_rollout_metrics as compute_math_rollout_metrics,
)
from rlinf.utils.metric_utils import (
    append_to_dict,
    compute_loss_mask,
    compute_rollout_metrics,
    compute_split_num,
)
from rlinf.utils.nested_dict_process import (
    put_tensor_device,
    split_dict_to_chunk,
)
from rlinf.utils.placement import (
    HybridComponentPlacement,
    ModelParallelComponentPlacement,
)
from rlinf.utils.utils import (
    clear_memory,
    compute_entropy_from_logits,
    compute_logprobs_from_logits,
    cpu_weight_swap,
    get_loss_agg_func,
    masked_mean,
    reshape_entropy,
    retrieve_model_state_dict_in_cpu,
)
from rlinf.workers.rollout.utils import RankMapper


def process_nested_dict_for_adv(nested_dict, rollout_epoch):
    """
    original shape: [rollout_epoch x n_chunk_steps, bsz, num_action_chunks, ...]
    target shape: [n_chunk_steps, rollout_epoch x bsz, num_action_chunks, ...]
    """
    ret_dict = {}
    for key, value in nested_dict.items():
        if isinstance(value, torch.Tensor):
            new_value = value.reshape(
                rollout_epoch, -1, *value.shape[1:]
            )  # [rollout_epoch, n_chunk_step, bsz, ...]
            new_value = new_value.transpose(
                0, 1
            )  # [n_chunk_step, rollout_epoch, bsz, ...]
            new_value = new_value.reshape(new_value.shape[0], -1, *new_value.shape[3:])
            ret_dict[key] = new_value
        elif isinstance(value, dict):
            ret_dict[key] = process_nested_dict_for_adv(value, rollout_epoch)
    return ret_dict


def process_nested_dict_for_train(nested_dict, shuffle_id):
    ret_dict = {}
    for key, value in nested_dict.items():
        if key in ["dones", "terminations", "truncations", "prev_values"]:
            value = value[:-1]
        if "env_info" in key:
            raise NotImplementedError
        if value is None:
            ret_dict[key] = None
        if isinstance(value, torch.Tensor):
            ret_dict[key] = value.reshape(-1, *value.shape[2:])[shuffle_id]
        elif isinstance(value, dict):
            ret_dict[key] = process_nested_dict_for_train(value, shuffle_id)
    return ret_dict


def compute_rollout_train_kl(
    m_batch: dict, loss_mask: torch.Tensor
) -> Optional[torch.Tensor]:
    """
    Compute the masked mean of absolute difference between rollout and training logprobs.

    Args:
        m_batch: Dictionary containing 'rollout_logprobs' and 'recomputed_logprobs'.
        loss_mask: Mask tensor for computing weighted mean.

    Returns:
        Masked mean of abs(recomputed_logprobs - rollout_logprobs), or None if keys are missing.
    """
    if "rollout_logprobs" not in m_batch or "recomputed_logprobs" not in m_batch:
        return None
    rollout_logprobs = m_batch["rollout_logprobs"]
    recomputed_logprobs = m_batch["recomputed_logprobs"]
    kl = torch.abs(recomputed_logprobs - rollout_logprobs)
    return masked_mean(kl, loss_mask)


class FSDPActor(FSDPModelManager, Worker):
    def __init__(
        self,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
        cfg_fsdp: Optional[DictConfig] = None,
    ) -> None:
        """
        FSDPActor worker used to train the model with data from rollout workers.

        Args:
            cfg (DictConfig): The global yaml configuration.
            placement (ModelParallelComponentPlacement): The accelerator placement for actor worker.
        """
        if cfg_fsdp is None:
            cfg_fsdp = cfg.actor
        Worker.__init__(self)
        super().__init__(cfg_fsdp, self._world_size, self._rank)

        self.cfg = cfg

        self.response_len = (
            cfg.actor.model.encoder_seq_length - cfg.data.max_prompt_length
        )
        self.calculate_entropy = cfg.algorithm.calculate_entropy
        self.calculate_entropy_loss = (
            cfg.algorithm.entropy_bonus > 0 and self.calculate_entropy
        )
        self.kl_beta = cfg.algorithm.kl_beta
        self.kl_penalty_type = cfg.algorithm.kl_penalty_type
        self.reinpp_kl_beta = cfg.algorithm.get("reinpp_kl_beta", 0.0)
        self.combine_reference_model = cfg.actor.get("combine_reference_model", True)

        self.total_batch_size_per_dp = (
            cfg.data.rollout_batch_size * cfg.algorithm.group_size // self._world_size
        )

        self._rollout_group_name = cfg.rollout.group_name
        self._component_placement = placement
        self.is_pipeline = self._component_placement.is_disaggregated
        self.ref_policy_state_dict = None
        if self.is_pipeline:
            self._inference_group_name = cfg.inference.group_name
            self._inference_world_size = self._component_placement.get_world_size(
                "inference"
            )
            self._inference_dst_map: dict[int, list[str]] = {}
        else:
            self._inference_group_name = None
            self._inference_world_size = 0
            self._inference_dst_map = None
        self.loss_agg_func = get_loss_agg_func(cfg.algorithm.loss_agg_func)
        self.enable_offload = not self.is_pipeline and cfg.actor.get(
            "enable_offload", False
        )
        self.micro_batch_size = cfg.actor.micro_batch_size
        self.n_mini_batches = cfg.algorithm.n_minibatches
        self.task_type = cfg.runner.task_type
        self.entropy_op_type = cfg.algorithm.get("entropy_op_type", "flash_attn")
        self.enable_dp_load_balance = cfg.actor.get("enable_dp_load_balance", False)
        self.lr_sched_sync_with_optim = cfg.actor.get("lr_sched_sync_with_optim", True)
        self.enable_dynamic_batch_size = cfg.runner.get(
            "enable_dynamic_batch_size", False
        )
        if self.is_pipeline:
            assert not self.enable_dp_load_balance, (
                "DP load balance is not supported in pipeline mode."
            )
            assert not self.enable_dynamic_batch_size, (
                "Dynamic batch size is not supported in pipeline mode."
            )
        self.max_tokens_per_mbs = cfg.runner.get("max_tokens_per_mbs", 2048)
        self.variable_seq_lengths = self.cfg.actor.model.get(
            "variable_seq_lengths", False
        )

    def init_worker(self) -> None:
        """
        Initialize the actor worker. build the model and use corresponding training backend
        (FSDP/FSDP2) to wrap it. If needed, offload model parameters and optimizer states to CPU.
        If kl_beta > 0, retrieve the reference policy model state dict to CPU.
        If mode is disaggregated, setup which inference ranks it needs to sync weights to by
        doing a handshake with inference workers.
        """
        self.setup_model_and_optimizer()
        if (
            self.kl_beta > 0 or self.reinpp_kl_beta > 0
        ) and self.combine_reference_model:
            self.ref_policy_state_dict = retrieve_model_state_dict_in_cpu(self.model)
            self.offload_model_buffer = {}

        if self.enable_offload and not self.is_pipeline:
            self.offload_param_and_grad()
            self.offload_optimizer()
        self._setup_rollout_weight_dst_ranks()

    def _setup_rollout_weight_dst_ranks(self) -> None:
        """Setup destination ranks for token and weight communication."""
        rank_map = RankMapper.get_actor_rank_to_rollout_rank_map(
            self._component_placement
        )
        self._weight_dst_rank_in_rollout = rank_map[self._rank]
        self.log_info(
            f"Actor rank {self._rank} will send weights to {self._weight_dst_rank_in_rollout}"
        )

    def del_reshard_state_dict(self) -> None:
        """Just for interface compatibility with MegatronActor."""
        pass

    def sync_model_to_inference(self) -> None:
        """
        Sync the model's full state dict to the inference worker.
        The model state_dict is the reference of actor's model
        parameters(by setting cpu_offload=False).
        """
        if not self._inference_dst_map:
            self._strategy.setup_actor_sync_inference_ranks(self)

        if self.enable_offload and not self.is_optimizer_offloaded:
            self.offload_optimizer()

        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device, False)

        inference_state_dict = self.get_model_state_dict(
            cpu_offload=False, full_state_dict=False
        )
        # NOTE: we have already know which inference rank needs which params
        # by calling _strategy.setup_actor_sync_inference_ranks() to do handshake
        # with each inference rank. just send them accordingly.
        for rank, needed_params in self._inference_dst_map.items():
            sended_params = {}
            for name in needed_params:
                if name in inference_state_dict:
                    # mentioned again, no ShardedTensor here.
                    sended_params[name] = (
                        inference_state_dict[name].to_local()
                        if isinstance(inference_state_dict[name], DTensor)
                        else inference_state_dict[name]
                    )
            self.send(
                object=sended_params,
                dst_group_name=self._inference_group_name,
                dst_rank=rank,
                async_op=True,
            )

        if self.enable_offload and not self.is_weight_offloaded:
            self.offload_param_and_grad()

        torch.distributed.barrier()

    @Worker.timer("actor/sync_model_to_rollout")
    def sync_model_to_rollout(self):
        """
        Sync the model's full state dict to the rollout worker.
        """
        if self.enable_offload:
            if not self.is_optimizer_offloaded:
                self.offload_optimizer()

            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device, False)

        rollout_dtype = None
        if self._cfg.get("sync_precision", None) is not None:
            rollout_dtype = torch_dtype_from_precision(self._cfg.sync_precision)

        rollout_state_dict = self.get_model_state_dict(
            cpu_offload=False, full_state_dict=False
        )
        has_visual = any("visual." in k for k in rollout_state_dict.keys())
        model_bucket_list = self.divide_model_to_bucket(rollout_state_dict, has_visual)
        del rollout_state_dict
        send_handles = []
        buffer = {}
        for bucket_idx, model_bucket in enumerate(model_bucket_list):
            for k, v in model_bucket.items():
                if isinstance(v, DTensor):
                    v = v.full_tensor()
                if rollout_dtype is not None:
                    v = v.to(rollout_dtype)
                if not self.is_pipeline:
                    v = reduce_tensor(v)
                buffer[k] = v
            if bucket_idx == 0:
                buffer["bucket_length"] = len(model_bucket_list)

            for send_handle in send_handles:
                send_handle.wait()
            send_handles = []

            if not self.is_pipeline:
                send_handle = self.send(
                    buffer,
                    self._rollout_group_name,
                    self._weight_dst_rank_in_rollout,
                    async_op=True,
                )
                send_handles.append(send_handle)
            else:
                for rank in self._weight_dst_rank_in_rollout:
                    send_handle = self.send(
                        buffer,
                        self._rollout_group_name,
                        rank,
                        async_op=True,
                    )
                    send_handles.append(send_handle)
            buffer = {}

        for send_handle in send_handles:
            send_handle.wait()

        if self.enable_offload:
            assert not self.is_weight_offloaded, (
                "weight should be offloaded in sync_model_to_rollout"
            )
            self.offload_param_and_grad()

        clear_memory(sync=False)

    def get_batch(
        self, channel: Channel
    ) -> tuple[dict[str, torch.Tensor], RolloutResult]:
        result: RolloutResult = channel.get()

        batch = result.to_actor_batch(
            self.cfg.data.max_prompt_length,
            self.cfg.actor.model.encoder_seq_length,
            self.tokenizer.eos_token_id,
        )
        return batch, result

    def get_dynamic_batch_as_much(
        self,
        input_channel: Channel,
        min_result_len: int,
        max_result_len: int,
        cliped_results=[],
        unfinished_result=None,
    ):
        assert not input_channel.is_local
        rollout_results = cliped_results
        # get min_result_len
        while len(rollout_results) < min_result_len:
            if unfinished_result is not None:
                rollout_result: RolloutResult = unfinished_result.wait()
                unfinished_result = None
            else:
                rollout_result: RolloutResult = input_channel.get()
            rollout_results.append(rollout_result)

        # try to get result as much
        # get result in every 0.1s and do all reduce to get the min result between dp (result_len)
        # stop at: the min result between dp (result_len) is same as the last min result
        last_result_len = 0
        result_len = len(rollout_results)
        time_until = time.time() + 0.1
        while last_result_len < result_len:
            if len(rollout_results) < max_result_len:
                if unfinished_result is None:
                    unfinished_result = input_channel.get(async_op=True)
                else:
                    time.sleep(0.001)
                if unfinished_result.done():
                    rollout_results.append(unfinished_result.wait())
                    unfinished_result = None
                if time.time() >= time_until:
                    last_result_len = result_len
                    result_len = all_reduce_int(len(rollout_results))
                    if last_result_len < result_len:
                        time_until = time.time() + 0.1
            else:
                last_result_len = result_len
                result_len = all_reduce_int(len(rollout_results))

        cliped_results = list(rollout_results[result_len:])
        rollout_results = rollout_results[:result_len]

        batches = []
        for rollout_result in rollout_results:
            batch = rollout_result.to_actor_batch(
                self.cfg.data.max_prompt_length,
                self.cfg.actor.model.encoder_seq_length,
                self.tokenizer.eos_token_id,
            )
            batches.append(batch)

        batch = RolloutResult.merge_batches(batches)
        rollout_result = RolloutResult.merge_result_list(rollout_results)
        return batch, rollout_result, result_len, cliped_results, unfinished_result

    @staticmethod
    def _split_to_micro_batch(
        batch,
        enable_dynamic_batch_size: bool,
        *,
        max_tokens_per_mbs: Optional[int] = None,
        split_num,
    ):
        if enable_dynamic_batch_size:
            (
                micro_batches_iter,
                _,
                micro_batch_cnt,
                dbs_indices,
            ) = split_dynamic_batch_size(
                batch=batch,
                cp_world_size=1,
                vpp_world_size=1,
                max_tokens_per_mbs=max_tokens_per_mbs,
                microbatch_group_size_per_vp_stage=1,
            )
        else:
            micro_batch_cnt = split_num
            micro_batches_iter = get_iterator_k_split(batch, micro_batch_cnt)
            dbs_indices = None
        return micro_batches_iter, micro_batch_cnt, dbs_indices

    def _load_weight_and_optimizer(self) -> None:
        # Acquire the GPUs to ensure that no one is using them before loading models
        # Otherwise, it may lead to OOM
        with self.device_lock:
            if not self.enable_offload:
                return
            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device)
            if self.is_optimizer_offloaded:
                self.load_optimizer(self.device)

    def compute_logprobs(self, logits, target):
        return compute_logprobs_from_logits(
            logits,
            target,
            op_type=self.entropy_op_type,
        )

    def forward_batch(
        self, m_batch: dict[str, torch.Tensor], calculate_entropy: bool = False
    ) -> torch.Tensor:
        input_ids = m_batch["input_ids"]
        attention_mask = m_batch["attention_mask"]
        position_ids = m_batch["position_ids"]

        multi_modal_inputs = {}
        if "multi_modal_inputs" in m_batch.keys():
            for key in m_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat(
                    [inputs[key] for inputs in m_batch["multi_modal_inputs"]],
                    dim=0,
                ).to(Worker.torch_device_type)

        if self.enable_dynamic_batch_size or self.variable_seq_lengths:
            max_seq_len_pack = self.max_tokens_per_mbs
            max_seq_len_unpack = self.cfg.actor.model.encoder_seq_length
            max_prompt_len = self.cfg.data.max_prompt_length
            max_response_len = max_seq_len_unpack - max_prompt_len
            idx_starts, idx_ends = prepare_pack_fsdp(m_batch, max_prompt_len)

            input_ids, position_ids, attention_mask = pack_fsdp_input(
                input_ids,
                position_ids,
                idx_starts=idx_starts,
                idx_ends=idx_ends,
                max_seq_len_pack=max_seq_len_pack,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_to_fixed_len=not self.variable_seq_lengths,
            )

        with self.amp_context:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                **multi_modal_inputs,
            )

        logits: torch.Tensor = outputs.logits

        logits.div_(self.cfg.algorithm.sampling_params.temperature)

        if self.enable_dynamic_batch_size or self.variable_seq_lengths:
            logprobs = unpack_fsdp_logprobs(
                logits,
                input_ids,
                idx_starts=idx_starts,
                idx_ends=idx_ends,
                max_seq_len_unpack=max_seq_len_unpack,
                eos_token_id=self.tokenizer.eos_token_id,
                compute_logprobs_fn=self.compute_logprobs,
            )
            logprobs = logprobs[:, -max_response_len:]
        else:
            # (bsz, response_length, vocab_size)
            logits = logits[:, -self.response_len - 1 : -1, :]
            responses = input_ids[:, -self.response_len :]
            logprobs = self.compute_logprobs(logits, responses)

        if calculate_entropy:
            entropy = compute_entropy_from_logits(logits)

            if self.enable_dynamic_batch_size or self.variable_seq_lengths:
                entropy = unpack_sequences(
                    entropy, idx_starts, idx_ends, max_seq_len_unpack, pad_val=0
                )[:, -self.response_len :]

            return logprobs, entropy

        return logprobs

    def inference_step(
        self,
        batch: dict[str, torch.Tensor],
        num_sequences: int,
        compute_ref_logprobs: bool,
    ):
        micro_batches_iter, _, dbs_indices = self._split_to_micro_batch(
            batch,
            self.enable_dynamic_batch_size,
            max_tokens_per_mbs=self.max_tokens_per_mbs,
            split_num=num_sequences
            // self.cfg.algorithm.logprob_forward_micro_batch_size,
        )
        if self.enable_dynamic_batch_size:
            indices = sum(dbs_indices, [])
            revert_indices = torch.tensor(
                get_reverse_idx(indices),
                dtype=torch.long,
            )
        micro_batches = list(micro_batches_iter)

        recomputed_logprobs, ref_logprobs = None, None

        # Recompute logprobs
        recomputed_logprobs = torch.cat(
            [self.forward_batch(batch) for batch in micro_batches]
        ).cpu()

        if self.enable_dynamic_batch_size:
            assert len(indices) == recomputed_logprobs.size(0), (
                f"Dynamic batch size indices length {len(indices)} does not equal "
                f"output length {recomputed_logprobs.size(0)}"
            )
            recomputed_logprobs = recomputed_logprobs[revert_indices]

        # Ref logprobs
        if compute_ref_logprobs:
            assert self.ref_policy_state_dict is not None, (
                "Reference policy state dict is None but compute_ref_logprobs is True"
            )
            with cpu_weight_swap(
                self.model,
                self.ref_policy_state_dict,
                self.offload_model_buffer,
            ):
                ref_logprobs = torch.cat(
                    [self.forward_batch(batch) for batch in micro_batches]
                ).cpu()

                if self.enable_dynamic_batch_size:
                    assert len(indices) == ref_logprobs.size(0), (
                        f"Dynamic batch size indices length {len(indices)} does not equal "
                        f"output length {ref_logprobs.size(0)}"
                    )
                    ref_logprobs = ref_logprobs[revert_indices]

        return recomputed_logprobs, ref_logprobs

    def run_inference(
        self,
        input_channel: Channel,
        output_channel: Channel,
        compute_ref_logprobs: bool,
        do_offload=False,
    ):
        """
        Compute prev/ref logprobs using the actor Model's forward.

        Args:
            input_channel: The input channel to read from.
            output_channel: The output channel to send results to.
            compute_ref_logprobs: Whether to compute reference logprobs.
            do_offload: Whether offload weights after inference is done
        """
        assert not do_offload, (
            "do_offload argument of run_inference/run_training is not supported in FSDP for now"
        )

        inference_split = self.cfg.actor.get("inference_split", None)
        if inference_split is None:
            if not self.is_pipeline:
                inference_split = 1
            else:
                inference_split = self.cfg.algorithm.n_minibatches
        assert self.total_batch_size_per_dp % inference_split == 0, (
            f"FSDPActor: total_batch_size_per_dp[{self.total_batch_size_per_dp}] should be divisible by inference_split[{inference_split}]"
        )

        min_result_len = 1
        max_result_len = (
            self.cfg.data.rollout_batch_size // self._world_size // inference_split
        )
        if not self.is_pipeline:
            min_result_len = max_result_len
            coll_rollout_results = []
        total_result_len = 0
        total_result_len_per_dp = self.cfg.data.rollout_batch_size // self._world_size
        cliped_results, unfinished_result = [], None
        while total_result_len < total_result_len_per_dp:
            batch, rollout_result, result_len, cliped_results, unfinished_result = (
                self.get_dynamic_batch_as_much(
                    input_channel,
                    min(min_result_len, total_result_len_per_dp - total_result_len),
                    min(max_result_len, total_result_len_per_dp - total_result_len),
                    cliped_results,
                    unfinished_result,
                )
            )
            total_result_len += result_len
            self.log_debug(
                f"[dynamic inference rank-{self._rank}] inference result_len={result_len}, total_result_len={total_result_len}/{total_result_len_per_dp}"
            )
            self._load_weight_and_optimizer()
            self.model.eval()

            with self.worker_timer():
                with torch.no_grad():
                    recomputed_logprobs, ref_logprobs = self.inference_step(
                        batch, rollout_result.num_sequence, compute_ref_logprobs
                    )

                rollout_result.recomputed_logprobs = recomputed_logprobs

                # Ref logprobs
                if compute_ref_logprobs:
                    rollout_result.ref_logprobs = ref_logprobs

            if self.is_pipeline:
                # for pipeline mode, send after inference to reduce latency.
                # should do split to ensure actor won't get too much batches.
                split_results = RolloutResult.split_results(rollout_result, result_len)
                for split_result in split_results:
                    output_channel.put(split_result, async_op=True)
            else:
                coll_rollout_results.append(rollout_result)

        if not self.is_pipeline:
            # for coll mode, merge results to reduce send time.
            rollout_result = RolloutResult.merge_result_list(coll_rollout_results)
            split_results = RolloutResult.split_results(
                rollout_result,
                min(total_result_len, self.cfg.algorithm.n_minibatches),
            )
            for split_result in split_results:
                output_channel.put(split_result)
        assert total_result_len == total_result_len_per_dp, (
            f"Expected {total_result_len_per_dp} sequences from channel, but got {total_result_len}"
        )

    def training_step(
        self, batch: dict[str, torch.Tensor] | BatchResizingIterator
    ) -> tuple[dict[str, torch.Tensor], float, list[float]]:
        if isinstance(batch, dict):
            global_batch_size = batch["input_ids"].shape[0]
            assert global_batch_size % self.micro_batch_size == 0, (
                f"global batch size {global_batch_size} can not divide micro_batch_size {self.micro_batch_size}"
            )
            micro_batches_iter, micro_batch_cnt, _ = self._split_to_micro_batch(
                batch,
                self.enable_dynamic_batch_size,
                max_tokens_per_mbs=self.max_tokens_per_mbs,
                split_num=global_batch_size // self.micro_batch_size,
            )
            self.gradient_accumulation = micro_batch_cnt
        else:
            global_batch_size = self.total_batch_size_per_dp // self.n_mini_batches
            micro_batch_cnt = global_batch_size // self.micro_batch_size
            self.gradient_accumulation = micro_batch_cnt

            def iterator_wrapper():
                for _ in range(micro_batch_cnt):
                    yield next(batch)

            micro_batches_iter = iterator_wrapper()
        self.optimizer.zero_grad()
        mbs_metrics_list = {}
        for idx, m_batch in enumerate(micro_batches_iter):
            backward_ctx = self.before_micro_batch(
                self.model,
                is_last_micro_batch=(idx + 1) == micro_batch_cnt,
            )
            for k, v in m_batch.items():
                m_batch[k] = (
                    v.to(Worker.torch_device_type) if isinstance(v, torch.Tensor) else v
                )

            # batch for forward
            logprobs, entropy = self.forward_batch(m_batch, True)

            # batch for backward
            # Prefer recomputed_logprobs (from actor inference), fallback to rollout_logprobs
            old_logprobs = m_batch.get("recomputed_logprobs")
            if old_logprobs is None:
                old_logprobs = m_batch["rollout_logprobs"]
            advantages = m_batch["advantages"]
            ref_logprobs = None
            if "ref_logprobs" in m_batch:
                ref_logprobs = m_batch["ref_logprobs"]

            loss_mask = m_batch["response_mask"][:, -self.response_len :]

            clip_ratio = self.cfg.algorithm.ratio_clip_eps
            clip_ratio_low = self.cfg.algorithm.get("clip_ratio_low", None)
            clip_ratio_high = self.cfg.algorithm.get("clip_ratio_high", None)
            clip_ratio_low = (
                clip_ratio_low if clip_ratio_low is not None else clip_ratio
            )
            clip_ratio_high = (
                clip_ratio_high if clip_ratio_high is not None else clip_ratio
            )
            clip_ratio_c = self.cfg.algorithm.get("clip_ratio_c", 3.0)

            if self.cfg.algorithm.get("importance_sampling_fix", False):
                if (
                    "rollout_logprobs" not in m_batch
                    or "recomputed_logprobs" not in m_batch
                ):
                    raise ValueError(
                        "importance_sampling_fix requires both rollout_logprobs and recomputed_logprobs"
                    )
                rollout_logprobs = m_batch["rollout_logprobs"]
                recomputed_logprobs = m_batch["recomputed_logprobs"]
                advantages = advantages * torch.clamp(
                    (recomputed_logprobs - rollout_logprobs).exp(),
                    max=self.cfg.algorithm.importance_sampling_clip,
                )

            loss, mbs_metrics_data = policy_loss(
                task_type=self.task_type,
                loss_type=self.cfg.algorithm.loss_type,
                loss_agg_func=self.loss_agg_func,
                logprobs=logprobs,
                old_logprobs=old_logprobs,
                advantages=advantages,
                clip_ratio_c=clip_ratio_c,
                clip_ratio_low=clip_ratio_low,
                clip_ratio_high=clip_ratio_high,
                loss_mask=loss_mask,
                clip_log_ratio_min=self.cfg.algorithm.get("clip_log_ratio_min", None),
                clip_log_ratio_max=self.cfg.algorithm.get("clip_log_ratio_max", None),
                fast_path_zero_loss_mask=True,
            )

            entropy_loss = torch.tensor(
                0.0, device=Worker.torch_platform.current_device()
            )
            if self.calculate_entropy:
                entropy_loss = self.loss_agg_func(entropy, mask=loss_mask)
                if self.calculate_entropy_loss:
                    loss = loss - self.cfg.algorithm.entropy_bonus * entropy_loss

            kl_loss = torch.tensor(0.0, device=Worker.torch_platform.current_device())
            if self.kl_beta > 0 and ref_logprobs is not None:
                kld = kl_penalty(ref_logprobs, logprobs, self.kl_penalty_type)
                kl_loss = self.loss_agg_func(kld, loss_mask)
                loss = loss + kl_loss * self.kl_beta

            # add to log
            # scale loss for gradient accumulation and backprop
            final_loss_metric = loss.detach()
            loss = loss / self.gradient_accumulation
            with backward_ctx:
                self.grad_scaler.scale(loss).backward()

            mbs_metrics_data.update(
                {
                    "actor/final_loss": final_loss_metric,
                    "actor/entropy_loss": entropy_loss.detach(),
                    "actor/kl_loss": kl_loss.detach(),
                }
            )

            append_to_dict(mbs_metrics_list, mbs_metrics_data)

        grad_norm, lr_list = self.optimizer_step()

        if self.lr_sched_sync_with_optim:
            self.lr_scheduler.step()

        # display the degree of mismatch between training and rollout
        rollout_train_kl = compute_rollout_train_kl(m_batch, loss_mask)

        # aggregate metrics across micro-batches
        mean_metric_dict = {
            key: torch.mean(torch.stack(value))
            for key, value in mbs_metrics_list.items()
        }
        if rollout_train_kl is not None:
            mean_metric_dict["actor/rollout_train_kl"] = rollout_train_kl

        mean_metric_dict = all_reduce_dict(
            mean_metric_dict, op=torch.distributed.ReduceOp.AVG
        )

        mean_metric_dict["actor/grad_norm"] = float(grad_norm)
        mean_metric_dict["actor/lr"] = lr_list[0]
        return mean_metric_dict

    def run_training_pipeline(self, input_channel: Channel) -> tuple[dict, list]:
        self.model.train()
        train_batch_iterator = BatchResizingIterator(
            cfg=self.cfg,
            get_batch_fn=partial(self.get_batch, input_channel),
            micro_batch_size=self.micro_batch_size,
            total_batch_size=self.total_batch_size_per_dp,
            num_global_batches=self.n_mini_batches,
            forward_only=False,
        )
        train_batch_iterator.register_get_batch_handler(
            self.compute_advantages_and_returns
        )

        if self.cfg.algorithm.normalize_advantages:

            def normalize_advantages(batch: dict[str, torch.Tensor]):
                mask = batch["response_mask"][:, -self.response_len :]
                batch["advantages"] = masked_normalization(batch["advantages"], mask)
                return batch

            train_batch_iterator.register_global_batch_handler(normalize_advantages)

        self._load_weight_and_optimizer()
        training_metrics_list = []
        with self.worker_timer("run_training"):
            for _ in range(self.n_mini_batches):
                mean_metric_dict = self.training_step(batch=train_batch_iterator)
                training_metrics_list.append(mean_metric_dict)
            if not self.lr_sched_sync_with_optim:
                self.lr_scheduler.step()

        # Rollout metrics
        batch = train_batch_iterator.get_all_batches()
        rollout_metrics, _, _ = compute_math_rollout_metrics(
            batch, self.cfg.data.max_prompt_length, self.response_len
        )

        return rollout_metrics, training_metrics_list

    def _dp_load_balance(self, batch: dict[str, torch.Tensor]):
        batch_size = batch["input_ids"].shape[0]
        assert batch_size == self.total_batch_size_per_dp, (
            f"DP Load balance is only available when a single batch contains all data, e.g., in collocated mode. But got {batch_size=} and {self.total_batch_size_per_dp=}."
        )
        batch = RolloutDataBalance.from_rollout_batches(
            rollout_batches=batch,
            dp_world_size=torch.distributed.get_world_size(),
            dp_rank=torch.distributed.get_rank(),
            dp_group=torch.distributed.group.WORLD,
            partitioning_tool=get_seqlen_balanced_partitions,
        )
        return batch

    def run_training(
        self, input_channel: Channel, do_offload=False
    ) -> tuple[dict, list]:
        # Get all batches for this DP
        assert not do_offload, (
            "do_offload argument of run_inference/run_training is not supported in FSDP for now"
        )

        if self.is_pipeline:
            return self.run_training_pipeline(input_channel)

        batches = []
        recv_batch_size = 0
        while recv_batch_size < self.total_batch_size_per_dp:
            batch, rollout_result = self.get_batch(input_channel)
            batches.append(batch)
            recv_batch_size += rollout_result.num_sequence
        assert recv_batch_size == self.total_batch_size_per_dp, (
            f"Expected {self.total_batch_size_per_dp} sequences from channel, but got {recv_batch_size}"
        )
        global_batch = RolloutResult.merge_batches(batches)

        assert (
            "recomputed_logprobs" in global_batch or "rollout_logprobs" in global_batch
        )

        # Compute advantages and returns
        global_batch = self.compute_advantages_and_returns(global_batch)

        if self.enable_dp_load_balance:
            global_batch = self._dp_load_balance(global_batch)

        if self.cfg.algorithm.normalize_advantages:
            mask = global_batch["response_mask"][:, -self.response_len :]
            global_batch["advantages"] = masked_normalization(
                global_batch["advantages"], mask
            )

        # Must be called after batch is retrieved, which is when rollout has stopped
        # Otherwise, loading model might cause OOM
        self._load_weight_and_optimizer()

        mini_batches = get_iterator_k_split(
            global_batch,
            num_splits=self.cfg.algorithm.n_minibatches,
            shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
            shuffle_seed=self.cfg.actor.seed,
        )

        self.model.train()
        assert (
            self.cfg.actor.global_batch_size
            % (self.cfg.actor.micro_batch_size * self._world_size)
            == 0
        )

        training_metrics_list = []
        # Global batch iterations
        with self.worker_timer():
            for mini_batch in mini_batches:
                mean_metric_dict = self.training_step(batch=mini_batch)
                training_metrics_list.append(mean_metric_dict)
            if not self.lr_sched_sync_with_optim:
                self.lr_scheduler.step()

        # Rollout metrics
        rollout_metrics, _, _ = compute_math_rollout_metrics(
            global_batch, self.cfg.data.max_prompt_length, self.response_len
        )

        return rollout_metrics, training_metrics_list

    # Advantages and returns
    def compute_advantages_and_returns(self, batch: dict[str, torch.Tensor]):
        """Compute the advantages and returns.

        Args:
            batch (Dict[str, torch.Tensor]): The rollout batch.
        """
        with self.worker_timer():
            if batch.get("advantages", None) is None:
                mask = batch["response_mask"][:, -self.response_len :]
                logprob = batch.get("recomputed_logprobs")
                if logprob is None:
                    logprob = batch.get("rollout_logprobs")
                logprob = logprob.to(Worker.torch_device_type)

                advantages, _ = calculate_adv_and_returns(
                    task_type=self.task_type,
                    adv_type=self.cfg.algorithm.adv_type,
                    rewards=batch["rewards"].to(Worker.torch_device_type),
                    loss_mask=mask.to(Worker.torch_device_type),
                    group_size=self.cfg.algorithm.group_size,
                    kl_beta=self.reinpp_kl_beta,
                    kl_penalty_type=self.kl_penalty_type,
                    logprob=logprob,
                    ref_logprob=batch["ref_logprobs"].to(Worker.torch_device_type)
                    if "ref_logprobs" in batch
                    else None,
                    use_reinpp_baseline=self.cfg.algorithm.get(
                        "use_reinpp_baseline", False
                    ),
                )
                batch["advantages"] = advantages
        return batch


class OPSDConfigError(RuntimeError):
    """OPSD 설정·정의역 위반 — **삼켜지면 안 되는** 예외. `_opsd_joint_only` 등의 광범위 `except Exception` 은 이것을 다시 던진다.
    2026-09-23 실측: 과제별 가중이 bc_per_sample_sep 없이 호출되자 RuntimeError 가 except 에 잡혀 `_opsd_inloop_dead=True` 로
    OPSD 만 조용히 꺼진 채 런이 계속 돌았다 — "다른 방법으로 조용히 이어지는" 바로 그 실패다."""


class OPSDCollapse(RuntimeError):
    """증류 붕괴 판정. **광범위 except 가 삼키면 안 된다** — 잡는 쪽에서 반드시 되던진다.

    2026-09-21 13:5x 실측 사고: 가드가 회차 5 에서 붕괴를 판정하고 RuntimeError 를 던졌는데,
    호출부(_opsd_mp_plan_next_epoch 를 감싼 `except Exception`)가 "다음 회차 계획 실패"로
    강등해 로그만 찍고 학습이 계속 돌았다. 멈추라고 만든 장치가 경고로 바뀌어 있었다.
    """


class EmbodiedFSDPActor(FSDPModelManager, Worker):
    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        super().__init__(cfg.actor, self._world_size, self._rank)
        self.cfg = cfg
        self._env_group_name = cfg.env.group_name
        self._rollout_group_name = cfg.rollout.group_name
        self._component_placement = HybridComponentPlacement(cfg, Cluster())

        # stage_num: default to 2, use for pipeline rollout process
        self.stage_num = cfg.rollout.pipeline_stage_num
        self.enable_offload = self.cfg.actor.get("enable_offload", False)
        self.entropy_op_type = self.cfg.algorithm.get("entropy_op_type", "torch")

        self.enable_sft_co_train = cfg.actor.get("enable_sft_co_train", False)
        self.version = 0
        if self.enable_sft_co_train:
            self._build_sft_data_loader()

        # create weight syncer
        weight_syncer_cfg = OmegaConf.select(cfg, "weight_syncer")
        self.weight_syncer = WeightSyncer.create(weight_syncer_cfg)

        assert (
            self.cfg.actor.global_batch_size
            % (self.cfg.actor.micro_batch_size * self._world_size)
            == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"

        self.gradient_accumulation = (
            self.cfg.actor.global_batch_size
            // self.cfg.actor.micro_batch_size
            // self._world_size
        )
        self.update_epoch = self.cfg.algorithm.get("update_epoch", 1)

        self._sync_weight_comm_options = self.weight_syncer.comm_options

        self._is_weight_sender = self._rank == 0
        self._actor_world_size = self._world_size
        self._rollout_all_ranks = list(
            range(self._component_placement.get_world_size("rollout"))
        )

    # ── 완전한 resume (2026-09-06 사용자 지시 "다시 시작해도 이어질 수 있게") ──────────────────────────
    #   FSDP 전략이 모델·옵티마이저·LR 스케줄러를 dcp 로 저장/복원하고(strategy/base.py), 여기서는 그 위에
    #   OPSD 게이트 상태와 optimizer_steps 를 opsd_state.json 으로 함께 남긴다. 롤아웃 가중치는 weight_syncer 의
    #   init_sync(첫 동기화에 전체 가중치 전송, patch_syncer.yaml 기본 enabled) 로 복원된 액터와 일치시킨다.
    _OPSD_STATE_KEYS = ("_opsd_p_task", "_opsd_w_task", "_opsd_p_ema", "_opsd_p_epoch", "_opsd_gap_task", "_opsd_gap_ref",
                        "_opsd_jp", "_opsd_jdir", "_opsd_epoch_n",   # joint 자기증류 p[k,유형]·방향, 회차 카운터 (2026-09-17)
                        "_opsd_ratchet_best", "_opsd_ratchet_ep",     # 래칫 교사 최고 점수·승격 회차 (2026-09-18)
                        "_opsd_lam_best", "_opsd_lam_eff",            # adaptive λ 의 최고 점수·현재 λ (2026-09-18)
                        "_opsd_lam_hist",                             # 창 모드(OPSD_LAMBDA_BEST_WINDOW)의 최근 점수 이력 (2026-09-19)
                        "_opsd_lam_task", "_opsd_tw_anchor",          # 과제별 λ(손실 가중) · 과제별 교사 앵커 — OPSD_LAMBDA_TASKW (2026-09-23)
                        "_opsd_ppo_lr_scale", "_opsd_cf_last",        # clip_fraction 목표 PPO lr 제어기의 배율·직전 cf (2026-09-19)
                        "_opsd_ppo_lr0",                              # PPO 전용 Adam 의 **기준** lr (배율 미적용). 2026-09-22 21:0x:
                                                                      #   ckpt 의 aux state_dict 는 param_groups 의 lr 을 안 되살린다 —
                                                                      #   저장 안 하면 재개 때 기준을 배율로 나눠 절반이 됐다(실측 2.5e-6→1.25e-6).
                        "_opsd_mp_ema", "_opsd_mp_n",                 # multi-prompt: 프롬프트별 성공률 EMA·관측 수 [F] (2026-09-19)
                        "_opsd_mp_pocket", "_opsd_mp_qpos", "_opsd_mp_chal",   # 포켓: 현직 교사 flat[K]·도전자 큐 위치[K]·시험 중 도전자 flat[K]
                        "_opsd_mp_tsc", "_opsd_mp_rounds", "_opsd_mp_incbuf",  # 포켓 2 단계 시험의 누적 (ch_s, ch_n, inc_s, inc_n)[K,4] ·
                                                                      #   라운드 수[K] · **직전 현직 회차**의 (s, n)[K,2] — 짝 비교용 버퍼
                        "_opsd_mp_reg_hash",                          # multi-prompt: 문장 집합 해시 — 바뀌면 위 전부를 리셋 (float 로 저장)
                        "_opsd_guard_base_tr", "_opsd_guard_base_ls", "_opsd_guard_run",
                        "_opsd_mp_t3c_teacher")     # t3c 교사 교체 상태 [K] (2026-09-21)   # 붕괴 감지기: 회차 1 기준선(교사 슬롯·언어민감도)·연속 위반 수 (2026-09-21)
                                                                      #   ⚠ 배율이 빠지면 재개 때 lr 이 초기값으로 튀어 제어가 처음부터 다시 수렴한다
                                                                      #   ⚠ 이게 빠지면 재개 때 창이 비어 첫 회차의 자기 점수가 최고가 된다 → r=1 → λ=λmax 로 튄다
    _OPSD_PLAIN_LIST_KEYS = ("_opsd_lam_hist", "_opsd_lam_task", "_opsd_tw_anchor")   # 텐서가 아니라 파이썬 list 로 복원해야 하는 키

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        # ── rolling 저장은 full_weights.pt(16GB) 를 생략한다 (2026-09-17, 속도만). 재개(runner.resume_dir)는 dcp 만 읽고,
        #   내보내기(export_rl_ckpt.py)는 체인 규약상 save_interval 배수에서만 한다. 매 회차 NFS 에 16GB 를 더 쓰던 것(회차당 ~2분)을 없앤다.
        #   1회차·save_interval 배수는 종전대로 둘 다 저장. OPSD_ROLLING_FULL_WEIGHTS=1 이면 종전 동작(전부 저장).
        _interval = int(self.cfg.runner.get("save_interval", 0) or 0)
        _rolling = (int(step) != 1) and (_interval <= 0 or int(step) % _interval != 0)
        _skip = _rolling and True
        _saved = None
        if _skip:
            try:
                from omegaconf import open_dict as _od
                _saved = bool(self._cfg.fsdp_config.get("save_full_model_weights", True))
                with _od(self._cfg.fsdp_config):
                    self._cfg.fsdp_config.save_full_model_weights = False
                print(f"[opsd-ckpt] step={step} rolling 저장 — full_weights.pt 생략 (dcp 만; 재개에 충분, 내보내기는 {_interval} 배수에서)", flush=True)
            except Exception as _e:
                print(f"[opsd-ckpt] ⚠ full_weights 생략 설정 실패(종전대로 전부 저장): {_e}", flush=True); _saved = None
        try:
            super().save_checkpoint(save_path, step)
        finally:
            if _saved is not None:
                try:
                    with _od(self._cfg.fsdp_config):
                        self._cfg.fsdp_config.save_full_model_weights = _saved
                except Exception:
                    pass
        try:
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            if (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
                import json as _json
                st = {"global_step": int(step), "optimizer_steps": int(getattr(self, "optimizer_steps", 0)),
                      "version": int(getattr(self, "version", 0))}
                for k in self._OPSD_STATE_KEYS:
                    v = getattr(self, k, None)
                    if v is None:
                        continue
                    # ⚠ list/tuple 도 받아야 한다. float(list) 는 TypeError 이고, 이 블록의 except 가 그걸
                    #   삼켜 **opsd_state.json 전체가 안 써진다** — 이력 하나 때문에 게이트 상태를 다 잃는다.
                    if torch.is_tensor(v):
                        st[k] = v.detach().float().cpu().tolist()
                    elif isinstance(v, (list, tuple)):
                        st[k] = [float(x) for x in v]
                    else:
                        st[k] = float(v)
                # ── 이 체크포인트가 **어떤 교사로** 학습됐는지 같이 남긴다 (2026-09-21 08:3x 사용자 지시
                #    "교사가 바뀌는 지점을 같이 export"). 교체가 일어나면 step 마다 값이 달라지므로,
                #    나중에 s10 과 s15 를 비교할 때 교사가 바뀐 구간인지 바로 가릴 수 있다.
                try:
                    _tn = self._opsd_teacher_now()
                    if _tn:
                        st["_opsd_teacher_prompts"] = _tn
                except Exception:
                    pass
                tmp = os.path.join(save_path, "opsd_state.json.tmp")
                with open(tmp, "w") as f:
                    _json.dump(st, f, indent=1)
                os.replace(tmp, os.path.join(save_path, "opsd_state.json"))
                print(f"[opsd-ckpt] 저장 step={step} optimizer_steps={st['optimizer_steps']} "
                      f"gate={{{', '.join(k for k in self._OPSD_STATE_KEYS if k in st)}}} → {save_path}", flush=True)
        except Exception as _e:
            print(f"[opsd-ckpt] ⚠ opsd_state.json 저장 실패(무시): {_e}", flush=True)

    def load_checkpoint(self, load_path: str) -> None:
        super().load_checkpoint(load_path)
        import json as _json
        p = os.path.join(load_path, "opsd_state.json")
        if not os.path.isfile(p):
            print(f"[opsd-ckpt] ⚠ {p} 없음 — 모델·옵티마이저만 복원(게이트 상태는 첫 회차에 다시 추정)", flush=True)
            return
        try:
            st = _json.load(open(p))
            self.optimizer_steps = int(st.get("optimizer_steps", 0))
            self.version = int(st.get("global_step", st.get("version", 0)))
            dev = Worker.torch_platform.current_device()
            for k in self._OPSD_STATE_KEYS:
                if k in st:
                    v = st[k]
                    # ⚠ 대부분의 게이트 상태는 텐서지만 _opsd_lam_hist 는 **순수 파이썬 list** 여야 한다.
                    #   텐서로 되살리면 max(_hist) 가 텐서를 돌려주고 λ 가 텐서로 번진다.
                    if k in self._OPSD_PLAIN_LIST_KEYS:
                        setattr(self, k, [float(x) for x in v] if isinstance(v, (list, tuple)) else [float(v)])
                    else:
                        setattr(self, k, torch.tensor(v, dtype=torch.float32, device=dev) if isinstance(v, list) else float(v))
            try:
                self._opsd_update_lambda_taskwise(init=True)
            except Exception as _e:
                print(f"[opsd-tw] ⚠ 복원 직후 과제별 λ 계산 실패(회차 끝에 다시 계산한다): {_e!r}", flush=True)
            self._opsd_resumed_from = load_path
            print(f"[opsd-ckpt] 복원 step={self.version} optimizer_steps={self.optimizer_steps} "
                  f"gate={{{', '.join(k for k in self._OPSD_STATE_KEYS if k in st)}}} ← {load_path}", flush=True)
        except Exception as _e:
            import traceback as _tb
            print(f"[opsd-ckpt] ⚠ opsd_state.json 복원 실패(무시): {_e}", flush=True); _tb.print_exc()

    def init_worker(self) -> None:
        """
        Initialize the actor worker. build the model and use corresponding training backend,
        if needed, offload model parameters and optimizer states to CPU.
        """
        self.setup_model_and_optimizer()

        if self.enable_offload:
            self.offload_param_and_grad()
            self.offload_optimizer()

    def model_provider_func(self) -> nn.Module:
        model = get_model(self.cfg.actor.model)
        if model is None:
            model = super().model_provider_func()

        if self.cfg.runner.get("ckpt_path", None):
            model_dict = torch.load(self.cfg.runner.ckpt_path)
            model.load_state_dict(model_dict)

        return model

    def get_rollout_state_dict(self) -> dict:
        return self.get_model_state_dict(cpu_offload=False, full_state_dict=False)

    @Worker.timer("actor/sync_model_to_rollout")
    async def sync_model_to_rollout(self) -> None:
        if self.enable_offload:
            if not self.is_optimizer_offloaded:
                self.offload_optimizer()

            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device, False)

        state_dict = self.get_rollout_state_dict()

        async def send_func(data):
            if not self._is_weight_sender:
                return
            await self.broadcast(
                data,
                groups=[
                    (self._group_name, 0),
                    (self._rollout_group_name, self._rollout_all_ranks),
                ],
                src=(self._group_name, 0),
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()

        async def recv_func():
            return await self.recv(
                src_group_name=self._rollout_group_name,
                src_rank=0,
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()

        if not self.weight_syncer.sender_initialized():
            await self.weight_syncer.init_sender(
                state_dict=state_dict,
                send=send_func,
                recv=recv_func,
                param_names_need_sync=self.param_names_need_sync,
                is_sender=self._is_weight_sender,
            )

        version = (
            self.get_rollout_sync_version()
            if hasattr(self, "get_rollout_sync_version")
            else self.version
        )
        await self.weight_syncer.sync(state_dict, send_func, version=version)

        if self.enable_offload:
            assert not self.is_weight_offloaded, (
                "weight should be offloaded in sync_model_to_rollout"
            )
            self.offload_param_and_grad(True)

    @Worker.timer("actor/recv_traj")
    async def recv_rollout_trajectories(self, input_channel: Channel) -> None:
        """
        Receive rollout trajectories from rollout workers.

        Args:
            input_channel: The input channel to read from.
        """
        clear_memory(sync=False)

        send_num = self._component_placement.get_world_size("env") * self.stage_num
        recv_num = self._component_placement.get_world_size("actor")
        split_num = compute_split_num(send_num, recv_num)

        recv_list = []
        for _ in range(split_num):
            trajectory: Trajectory = await input_channel.get(async_op=True).async_wait()
            recv_list.append(trajectory)

        self.rollout_batch = convert_trajectories_to_batch(recv_list)

        self.rollout_batch = self._process_received_rollout_batch(self.rollout_batch)

    def _process_received_rollout_batch(
        self, rollout_batch: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """
        original shape: [rollout_epoch x n_chunk_steps, bsz, num_action_chunks, ...]
        target shape: [n_chunk_steps, rollout_epoch x bsz, num_action_chunks, ...]
        """
        rollout_epoch = self.cfg.env.train.rollout_epoch
        rollout_batch = process_nested_dict_for_adv(rollout_batch, rollout_epoch)

        if (
            not self.cfg.env.train.auto_reset
            and not self.cfg.env.train.ignore_terminations
        ):
            dones = rollout_batch[
                "dones"
            ]  # [n_chunk_step, rollout_epoch x bsz, num_action_chunks]
            loss_mask, loss_mask_sum = compute_loss_mask(dones)

            if self.cfg.algorithm.reward_type == "chunk_level":
                loss_mask = loss_mask.any(dim=-1, keepdim=True)
                loss_mask_sum = loss_mask_sum[..., -1:]

            rollout_batch["loss_mask"] = loss_mask
            rollout_batch["loss_mask_sum"] = loss_mask_sum
        # ── OPSD 국면 게이트용 진행도 φ (2026-09-01)
        #   배치는 [n_chunk_step, rollout_epoch x bsz, num_action_chunks] 이므로 dim 0 이
        #   에피소드 내 시간축이다. φ = step/(T-1) 을 같은 모양으로 만들어 두면 이후의
        #   reshape/shuffle 을 다른 키들과 **똑같이** 타고 마이크로배치까지 정렬돼 온다.
        #   근거: 개입 우위 실측 — φ<0.25 구간은 teacher 가 학생보다 **못하다**(4/4 과제 −12.5p).
        #   그 구간에 증류를 걸면 순손해이고, phasemix(φ≥0.25 만 강화)가 유일하게 성공한
        #   정교화였다. unified_sfb 는 전 구간에 걸고 있어 그 손해를 그대로 안고 있다.
        try:
            _ref = rollout_batch.get("rewards", None)
            if _ref is not None and _ref.dim() >= 2:
                _T = _ref.shape[0]
                _ph = (torch.arange(_T, device=_ref.device, dtype=_ref.dtype)
                       / max(_T - 1, 1)).reshape(_T, *([1] * (_ref.dim() - 1)))
                rollout_batch["opsd_phase"] = _ph.expand_as(_ref).contiguous()
        except Exception as _e:
            print(f"[opsd-sfb] φ 생성 실패(무시): {_e}", flush=True)

        # filter data by rewards
        if self.cfg.algorithm.get("filter_rewards", False):
            rewards = rollout_batch[
                "rewards"
            ]  # [n_chunk_step, batch, num_action_chunks]
            if rollout_batch.get("loss_mask", None) is not None:
                rewards = rewards * rollout_batch["loss_mask"]
            n_chunk_step, batch_size, num_action_chunks = rewards.shape

            group_size = self.cfg.algorithm.group_size
            assert batch_size % group_size == 0, (
                f"batch {batch_size} not divisible by group_size {group_size}"
            )
            n_prompts = batch_size // group_size

            # calculate rewards by prompt
            rewards = rewards.transpose(
                0, 1
            )  # [batch, n_chunk_step, num_action_chunks]
            rewards = rewards.reshape(rewards.shape[0], -1)  # [batch, n_step]
            reward_matrix = rewards.reshape(
                n_prompts, group_size, rewards.shape[-1]
            )  # [n_prompts, group_size, n_step]
            reward_matrix = reward_matrix.sum(dim=-1)  # [n_prompts, group_size]
            mean_reward_in_group = reward_matrix.mean(dim=1)  # [n_prompts]

            # mask
            reward_filter_mask = (
                mean_reward_in_group >= self.cfg.algorithm.rewards_lower_bound
            ) & (
                mean_reward_in_group <= self.cfg.algorithm.rewards_upper_bound
            )  # [n_prompts]

            # extend mask dimension
            reward_filter_mask = reward_filter_mask.repeat_interleave(
                group_size
            )  # [batch]
            reward_filter_mask = (
                reward_filter_mask.unsqueeze(0).expand(n_chunk_step, -1).unsqueeze(-1)
            )  # [n_chunk_step, batch, 1]

            # update loss_mask
            if rollout_batch.get("loss_mask", None) is not None:
                rollout_batch["loss_mask"] = (
                    reward_filter_mask & rollout_batch["loss_mask"]
                )
            else:
                rollout_batch["loss_mask"] = reward_filter_mask

        return rollout_batch

    def compute_advantages_and_returns(self) -> dict[str, torch.Tensor]:
        """
        Compute the advantages and returns.
        """
        kwargs = {
            "task_type": self.cfg.runner.task_type,
            "adv_type": self.cfg.algorithm.adv_type,
            "rewards": self.rollout_batch["rewards"],
            "dones": self.rollout_batch["dones"],
            "values": self.rollout_batch.get("prev_values", None),
            "gamma": self.cfg.algorithm.get("gamma", 1),
            "gae_lambda": self.cfg.algorithm.get("gae_lambda", 1),
            "group_size": self.cfg.algorithm.get("group_size", 8),
            "reward_type": self.cfg.algorithm.reward_type,
            "loss_mask": self.rollout_batch.get("loss_mask", None),
            "loss_mask_sum": self.rollout_batch.get("loss_mask_sum", None),
        }

        # ── 잠재함수 보상 shaping (2026-09-11 사용자 지시 "#3 부터"): r'_t = r_t + λ·w_k·(γΦ(s_{t+1})(1−done_t) − Φ(s_t)),
        #   Φ(s) = −d̃(s), d(s) = |log π_θ(a|s,specific) − log π_θ(a|s,vague)| (배치 표준화). 잠재차이 형태라 최적정책 불변(Ng 1999).
        #   sfppo(08-26)가 격차를 advantage 에 **직접** 밀어넣어 붕괴한 것과 다르다. d 는 gap-critic 과 같은 정의(성패 AUC 0.80~0.86).
        #   PPO 가중이 0 인 태스크(w≈1)에선 아무 효과가 없으므로 팔 정의에서 OPSD_W_MAX<1 로 PPO 하한을 둔다. OPSD_SHAPE_LAMBDA=0 이면 끔.
        _lam = 0.0
        if _lam > 0:
            try:
                kwargs["rewards"] = self._opsd_shape_rewards(kwargs["rewards"], kwargs["dones"], _lam,
                                                             float(kwargs["gamma"]))
            except Exception as _e:
                import traceback as _tb
                print(f"[opsd-shape] ⚠ shaping 실패(무시, 원 보상으로 진행): {_e}", flush=True); _tb.print_exc()
        advantages_and_returns = calculate_adv_and_returns(**kwargs)

        self.rollout_batch.update(advantages_and_returns)
        # night_exp 2 — 에피소드 성공 여부를 **샘플 단위**로 심는다.
        # 보상은 성공 시 1회 +1 이므로, env 축으로 합이 0 보다 크면 그 env 의 모든 청크가
        # "성공 궤적에서 나온 샘플"이다. advantages 와 같은 모양으로 맞춰 두면 이후 셔플·
        # 마이크로배치 분할이 알아서 따라온다(process_nested_dict_for_train 은 키 무관).
        try:
            _r = self.rollout_batch["rewards"]
            _lm = self.rollout_batch.get("loss_mask", None)
            _rr = _r * _lm if _lm is not None and _lm.shape == _r.shape else _r
            # ⚠ 2026-09-02: 보상 합으로 성공을 판정하면 **틀린다**.
            #   compute_bootstrap_rewards(env_worker.py:723) 가 절단(=시간초과=실패) env 의
            #   마지막 스텝에 γ·V(s_final) 를 더한다 → 실패도 sum>0 이 된다. critic 이
            #   학습되며 V 가 커져 오염이 심해진다. 실측:
            #     RLinf success_once  0.101 0.050 0.115 0.094 0.076 0.038 ... (epoch 0→9)
            #     보상합>0 기반 p_ema  0.116 0.378 0.654 0.794 0.977      ← 완전히 틀림
            #   결과로 "실패 표본" 마스크가 53.8%→3.8% 로 붕괴해 증류항이 스스로 죽었다.
            #   terminations = 목표 달성 종료(truncations = 시간초과)이므로 보상·bootstrap
            #   과 무관한 깨끗한 성공 신호다. Trajectory 필드라 batch 에 실려 있고
            #   process_nested_dict_for_train 이 [:-1] 로 길이도 맞춰준다.
            _term = self.rollout_batch.get("terminations", None)
            _T, _Bn = _r.shape[0], _r.shape[1]
            _src = "rewards[:-1]"
            _succ = None
            if _term is not None and _term.dim() >= 2 and _term.shape[1] == _Bn:
                _t3 = _term.reshape(_term.shape[0], _Bn, -1)[:_T]
                _cand = _t3.to(torch.bool).any(dim=-1).any(dim=0)          # [batch]
                if bool(_cand.any()) or True:
                    _succ, _src = _cand, "terminations"
            if _succ is None:
                # 폴백: bootstrap 은 **마지막 시간 인덱스에만** 더해지므로 그 스텝을 뺀다.
                _succ = (_rr[:-1].sum(dim=0).sum(dim=-1) > 0) if _T > 1 else (
                    _rr.sum(dim=0).sum(dim=-1) > 0)
            self.rollout_batch["opsd_success"] = (
                _succ[None, :, None].expand_as(_r).to(_r.dtype).contiguous())
            # ── epoch 단위 **env 성공률** (2026-09-02 사용자 지시)
            #   사용자 의도: 게이트의 p* = 0.40 은 "성공률 40%" 를 뜻한다.
            #   그런데 마이크로배치 EMA(0.98) 는 진동값의 **평균**으로 수렴해 낮게 읽었다:
            #     실측 success_once 정점 0.372 vs p_ema 0.276.
            #   여기서 env 단위 성공률을 그대로 계산해 게이트에 넣으면
            #   p* 가 문자 그대로 성공률이 된다 (RLinf 의 success_once 와 같은 정의).
            # ── 성공 지표 후보 전부 비교 (2026-09-02 23:30)
            #   v24 에서 terminations 기반 p 가 success_once 와 **33배** 어긋났다:
            #     success_once 0.115 → 0.013 → 0.015   내 p 0.109 → 0.195 → 0.289
            #   terminations 는 양봉이었다 — 대부분 2~5/32(6~16%)인데 16~17/32(50%)로 튄다.
            #   hard5 성공률 1.5% 에서 50% 발화 = 성공이 아니라 **경계 이벤트**를 센 것.
            #   원인: config:151 의 ignore_terminations=True 가 env 설정(False)을 덮어써
            #        성공 시 리셋되지 않고 성공상태가 유지돼 매 스텝 재발화하거나,
            #        시간초과 종료도 terminations 에 함께 표시된다.
            #   ⇒ 후보를 모두 찍어 success_once 와 대조한 뒤 게이트 입력을 고른다.
            #     OPSD_P_SOURCE = term | rew_all | rew_nolast | rew_max(기본)
            #     rew_max 는 희소 성공보상(+1)만 잡고 마지막 스텝(bootstrap γ·V≤~0.5)을 뺀다.
            try:
                _cand = {}
                _cand["term"] = float(_succ.float().mean())
                _cand["rew_all"] = float((_rr.sum(dim=0).sum(dim=-1) > 0).float().mean())
                if _T > 1:
                    _nl = _rr[:-1]
                    _cand["rew_nolast"] = float((_nl.sum(dim=0).sum(dim=-1) > 0).float().mean())
                    _cand["rew_max"] = float(
                        (_nl.reshape(_nl.shape[0], _nl.shape[1], -1).amax(-1).amax(0) > 0.5
                         ).float().mean())
                else:
                    _cand["rew_nolast"] = _cand["rew_all"]; _cand["rew_max"] = _cand["rew_all"]
                _pe_epoch = float(_cand.get('term', _cand["term"]))
                print("[opsd-pcand] " + " ".join(f"{k}={v:.4f}" for k, v in _cand.items())
                      + f"  → 사용={'term'}", flush=True)
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    _te = torch.tensor([_pe_epoch], dtype=torch.float32,
                                       device=Worker.torch_platform.current_device())
                    torch.distributed.all_reduce(_te, op=torch.distributed.ReduceOp.AVG)
                    _pe_epoch = float(_te.item())
                self._opsd_p_epoch = _pe_epoch
                # 회차 경계 카운터 (2026-09-16). ⚠ _opsd_p_epoch 은 **회차 성공률**이지 회차 번호가 아니다
                #   (덤프의 opsd_p_epoch 이 float32 스칼라). 교사 지연 동기화가 쓸 정수 카운터를 따로 센다.
                self._opsd_epoch_n = int(getattr(self, "_opsd_epoch_n", 0)) + 1
                print(f"[opsd-p] epoch env 성공률 = {_pe_epoch:.4f} "
                      f"(env {int(_succ.float().sum())}/{_succ.numel()})", flush=True)
                None      # 태스크별 w (terminations 기준, 2026-09-06)
                self._opsd_update_joint_dir(_succ)      # joint 자기증류 방향 p[k,유형]→dir_k (2026-09-17)
            except OPSDCollapse:
                raise                      # ⚠ 붕괴 판정은 강등하지 않는다 (2026-09-21 13:5x)
            except Exception:
                pass
            if not getattr(self, "_opsd_succ_logged", False):
                self._opsd_succ_logged = True
                _bad = float((_rr.sum(dim=0).sum(dim=-1) > 0).float().mean())
                print(f"[opsd-sf] 성공판정={_src} p={float(_succ.float().mean()):.3f} "
                      f"(구버전 보상합>0 = {_bad:.3f})", flush=True)
        except OPSDCollapse:
            raise                      # ⚠ 붕괴 판정은 강등하지 않는다 (2026-09-21 13:5x)
        except Exception as _e:
            print(f"[opsd-sf] 성공 플래그 생성 실패(무시): {_e}", flush=True)
        if kwargs["loss_mask"] is not None:
            self.rollout_batch.update({"loss_mask": kwargs["loss_mask"]})
        if kwargs["loss_mask_sum"] is not None:
            self.rollout_batch.update({"loss_mask_sum": kwargs["loss_mask_sum"]})

        rollout_metrics = compute_rollout_metrics(self.rollout_batch)
        return rollout_metrics

    # ─────────────────────────────────────────────────────────────────────
    # night_exp 2 — "성공하면 PPO / 실패하면 OPSD" (2026-08-25 사용자 설계)
    #
    # 실패 궤적에서 PPO 는 그 방향을 **일률적으로 억제**할 뿐 대안을 제시하지 않는다
    # (2026-08-25 실측: 실패 청크의 advantage 는 −1.6~0 의 균일 음수, credit assignment 없음).
    # 그래서 실패 샘플에 한해 신호를 **teacher(specific 프롬프트) 쪽 방향**으로 바꾼다.
    #
    #   L = 1(성공)·L_ppo  +  β·1(실패)·[ 같은 clipped surrogate, adv ← ⟨ε, μ_T−μ_s⟩/σ ]
    #
    # 가우시안 항등식으로 ⟨ε, μ_T−μ_s⟩/σ = (log π_T(a) − log π_s(a)) + ‖μ_T−μ_s‖²/2σ²
    # 이므로 **로그확률 차이**로 정확히 계산된다(둘째 항은 샘플별 상수 = 베이스라인, 뺀다).
    # 즉 "실제로 뽑은 행동이 teacher 조건에서 더 그럴듯했으면 +, 아니면 −".
    # 같은 surrogate 를 쓰므로 β 만으로 PPO 와 크기를 맞출 수 있다.
    # ─────────────────────────────────────────────────────────────────────
    def _opsd_teacher_aT(self, forward_inputs, swap: bool = False, noise=None):
        """교사 행동 a_T 와 교사 프롬프트 적중 마스크 (2026-09-06).

        OPSD_TEACHER_CACHE=1(기본) 이면 run_training 안에서 micro 위치별로 캐시한다. 같은 위치의 표본이 같은지는
        chains[:,0](롤아웃 초기 노이즈, 표본마다 고유) 지문으로 확인하고, 다르면 다시 계산한다.

        swap=True (2026-09-15, 바인딩 증폭): 대립쌍 맵(OPSD_SF_SWAP_MAP)으로 교사를 한 번 더 돌려 a_T^swap 을 만든다.
        캐시는 **별도 사전**을 쓰고 micro 위치 카운터는 **올리지 않는다** — 정상 호출이 방금 쓴 위치를 그대로 재사용한다
        (카운터를 두 번 올리면 캐시 정렬이 깨져 엉뚱한 표본의 a_T 를 돌려준다). 맵이 없으면 (None, None).
        """
        _imap = self._opsd_swapmap if swap else None
        if swap:
            self._opsd_sf_init()
            _imap = getattr(self, "_opsd_swapmap", None)
            if not _imap:
                return None, None
        _tt, _tm, _hit = self._opsd_teacher_tokens(
            forward_inputs["tokenized_prompt"], forward_inputs["tokenized_prompt_mask"], imap=_imap)
        if not swap:
            self._opsd_last_hit = _hit
        _use = False   # 살아있는 교사는 기본 캐시 없음 (2026-09-17)
        _per = int(getattr(self, "_opsd_aT_per_ue", 0) or 0)
        _cname = "_opsd_aTswap_cache" if swap else "_opsd_aT_cache"
        _pos, _fp = None, None
        if noise is not None:
            _use = False          # CRN: 두 호출이 같은 x0 를 써야 상쇄된다 — 한쪽만 캐시면 깨진다
        if _use and _per > 0 and "chains" in forward_inputs:
            if swap:
                _pos = getattr(self, "_opsd_aT_last_pos", None)
            else:
                _pos = getattr(self, "_opsd_aT_pos", 0) % _per
                self._opsd_aT_pos = getattr(self, "_opsd_aT_pos", 0) + 1
                self._opsd_aT_last_pos = _pos
            if _pos is not None:
                _fp = forward_inputs["chains"][:, 0].reshape(-1)[:64].detach().clone()
                _ent = getattr(self, _cname, {}).get(_pos)
                if _ent is not None and _ent[1].shape == _fp.shape and bool(torch.equal(_ent[1], _fp)):
                    if not swap:
                        self._opsd_aT_hits = getattr(self, "_opsd_aT_hits", 0) + 1
                    return _ent[0], _hit
        _tmodel = self._opsd_frozen_teacher()
        _tkw = dict(
            forward_inputs=forward_inputs, opsd_teacher_action=True,
            teacher_lang_tokens=_tt, teacher_lang_masks=_tm,
            num_steps=10,
            cfg_scale=None,
            teacher_noise=noise,
        )
        _aT = _tmodel(**_tkw)
        if _pos is not None:
            if not isinstance(getattr(self, _cname, None), dict):
                setattr(self, _cname, {})
            getattr(self, _cname)[_pos] = (_aT.detach(), _fp)
        return _aT, _hit

    def _opsd_fused_bc_ok(self):
        """PPO 결합 forward 에 BC suffix 를 함께 태울 수 있는가 (train_joint_forward 이고 joint_logprob 아님)."""
        # 결합 forward 는 PPO 와 BC 가 **같은 프롬프트 토큰**을 쓴다. 학생 지시문 치환이 켜져 있으면
        # 둘이 달라야 하므로 결합을 쓸 수 없다 — 분리 경로로 내린다(비용만 늘고 수치는 같다).
        if os.environ.get("OPSD_SF_STUDENT_MAP", ""):
            return False
        return False

    def _opsd_live_teacher(self, **kw):
        """OPSD_TEACHER_LIVE=1 — 학습 중인 정책 **자신**을 교사로 호출한다. 하는 일은 no_grad(그래디언트 차단) 하나다.
        FSDP(no_shard) 래퍼를 그대로 부르므로 LoRA·현재 옵티마이저 상태가 반영된 지금 가중치가 목표를 만든다.

        OPSD_TEACHER_BF16=1(기본) — 교사 forward 만 bf16 autocast 로 돈다 (2026-09-17 사용자 지시 "교사는 bf16 으로").
        ⚠ **학습 정밀도와 무관하다.** 가중치·그래디언트·옵티마이저는 fp32 그대로다(OPSD_FP32=1). 여기서 bf16 이 되는 것은
          교사 a_T 를 만드는 **추론 경로의 matmul** 뿐이고, 결과는 즉시 fp32 로 되돌려 BC 목표로 쓴다.
        ⚠ 왜 안전한가: a_T 는 호출마다 x~N(0,I) 에서 출발하는 확률 표본이고, 이 프로젝트 실측(analysis/teacher_spread.py)에
          표본 std 0.105 vs |a_T| 0.19 — 즉 **목표 자체의 무작위 흔들림이 55%** 다. bf16 반올림(상대 2e-3)은 그 아래로 묻힌다.
          그래도 근거를 추정에 두지 않도록, 첫 2회는 fp32 로도 계산해 상대차를 찍는다([opsd-tbf16]).
        ⚠ 이 경로는 bf16 **weight 저장**과 다르다. 그건 Adam 스텝이 반-ulp 아래로 떨어져 업데이트가 소실된다
          (엔진 openpi/__init__.py:120-143 실측표). 그래서 학습은 fp32 로 남긴다.
        """
        _n = int(getattr(self, "_opsd_live_n", 0)) + 1
        self._opsd_live_n = _n
        if _n == 1:
            print(f"[opsd-live] 교사 = 지금 최적화 중인 모델 자신 (지연 0 · a_T 캐시 "
                  + "꺼짐"
                  + f" · 교사 forward {'bf16 autocast'} · 학습은 fp32 불변)", flush=True)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _out = self.model(**kw)
            if torch.is_tensor(_out):
                _out = _out.to(torch.float32)
            # 첫 2회만: 같은 노이즈로 fp32 도 계산해 상대차를 실측한다(추정하지 않는다). teacher_noise 가 있어야 비교가 성립한다.
            if _n <= 2 and torch.is_tensor(_out) and kw.get("teacher_noise", None) is not None:
                try:
                    _ref = self.model(**kw)
                    _d = (_out - _ref).abs()
                    print(f"[opsd-tbf16] #{_n} bf16 vs fp32 교사 a_T: 최대차 {float(_d.max()):.5f} · 평균차 {float(_d.mean()):.5f} "
                          f"· |a_T| {float(_ref.abs().mean()):.4f} → 상대 {float(_d.mean()) / max(1e-9, float(_ref.abs().mean())):.4%} "
                          f"(교사 표본 자체의 흔들림은 약 55%)", flush=True)
                except Exception as _e:
                    print(f"[opsd-tbf16] 비교 생략: {_e}", flush=True)
            return _out

    def _opsd_frozen_teacher(self):
        """**동결 base pi0.5** 사본 (in-loop OPSD 교사). 최초 호출 시 lazy 로드.

        ⚠ 2026-09-02: 살아있는 학생 가중치에 프롬프트만 바꿔 교사로 쓰면 자기증류로
          발산한다(실측: success_once 0.306→0.0497, BC 손실은 오히려 하강).
          ep15/fmuniform 은 `TEACHER_MODE=frozen_pi05 TEACHER_CKPT=$BASE_CKPT` 로
          **별도 프로세스의 동결 base** 를 교사로 썼다. 그 구조를 액터 안으로 옮긴다.
        교사는 학습하지 않으므로 bf16 로 로드한다(rank 당 약 6.6GB).
        """
        return self._opsd_live_teacher

    def _opsd_sf_init(self):
        """sentencepiece 토크나이저 + 지시문 맵(student vague → teacher specific) 로드. 태스크 = teacher 문장 기준."""
        if hasattr(self, "_opsd_sp"):
            return
        import json as _json
        import sentencepiece as _spm
        from openpi.shared import download as _dl
        _pt = _dl.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
        with _pt.open("rb") as _f:
            self._opsd_sp = _spm.SentencePieceProcessor(model_proto=_f.read())
        _mp = os.environ["OPSD_SF_INSTR_MAP"]
        self._opsd_imap = _json.load(open(_mp))
        self._opsd_task_names = sorted(set(self._opsd_imap.values()))
        self._opsd_task_of_instr = {k: self._opsd_task_names.index(v) for k, v in self._opsd_imap.items()}
        # teacher 문장 자체도 키로 넣는다 (2026-09-07). instruction_type=specific 으로 돌리면
        # 프롬프트에 teacher 문장이 그대로 들어오는데, 맵은 vague 문장만 키로 갖고 있어
        # 전 표본이 미매칭(−1)이 됐다. 교사를 **학습과 같은 term 지표로** 재려면 필요하다.
        for _v in self._opsd_task_names:
            self._opsd_task_of_instr.setdefault(_v, self._opsd_task_names.index(_v))
        try:
            self._opsd_imap_mtime = os.path.getmtime(_mp)
        except OSError:
            self._opsd_imap_mtime = None
        # ── 최소대립쌍 맵 (2026-09-15, 언어 바인딩 배터리 결과): 교사 문장의 **경쟁 referent** 문장.
        #   docs/2026-09-15_1050_LANGUAGE_BINDING.md — 증류가 교사의 언어 의존을 깎는다(학생 LD < 교사 LD, Larger 는 +16.7→0.0).
        #   referent 축으로 증류 목표를 밀어 그 손실을 되돌린다(OPSD_BIND_LAMBDA). referent 가 없는 문장은 자기 자신 → 델타 0 → 효과 없음.
        # ── 학생 지시문 맵 (2026-09-16, 사용자 요청 #4 "specific PPO + vague OPSD 를 왔다갔다").
        #   instruction_type=specific 으로 롤아웃하면 **PPO 는 specific 에서** 정책을 올린다.
        #   그런데 그러면 증류의 학생 입력도 specific 이 돼 vague→specific 전이가 사라진다
        #   (학생·교사가 같은 문장을 보므로 언어 전이가 아니라 자기 자신을 베끼는 항이 된다).
        #   이 맵(specific → vague)이 있으면 **증류 항의 학생 프롬프트만** vague 로 되돌린다.
        #     PPO   : specific 관측·specific 프롬프트 → 교사(=동기화된 자기 자신)의 specific 성능이 오른다
        #     OPSD  : 학생 prompt=vague, 목표=a_T(specific) → 그 향상이 vague 로 내려온다
        #   둘이 같은 배치·같은 상태에서 번갈아 걸리므로 "왔다갔다 하며 같이 오른다".
        _st = os.environ.get("OPSD_SF_STUDENT_MAP", "")
        self._opsd_stumap = {}
        if _st:
            try:
                self._opsd_stumap = _json.load(open(_st))
            except Exception as _e:
                print(f"[opsd-stu] \u26a0 \ud559\uc0dd \uc9c0\uc2dc\ubb38 \ub9f5 \ub85c\ub4dc \uc2e4\ud328(\ubb34\uc2dc, \uce58\ud658 \uaebc\uc9d0): {_e}", flush=True)
        self._opsd_swapmap = {}
        print(f"[opsd-sf] 지시문 맵 {len(self._opsd_imap)}개 로드: {_mp} · 태스크 {len(self._opsd_task_names)}개"
              + (f" · 대립쌍 맵 {len(self._opsd_swapmap)}개" if self._opsd_swapmap else "")
              + (f" · 학생 맵(specific→vague) {len(self._opsd_stumap)}개" if self._opsd_stumap else ""), flush=True)
        # ── jointall 다중 학생 (OPSD_JOINT_STUDENTS=1, 2026-09-22 17:2x 사용자 지시): 학생 = 과제별 학습 10 문장 풀.
        #   교사는 종전 그대로 정식 specific(= _opsd_task_names[k]). 학생 문장은 과제 id 로 매핑해 두고, 롤아웃에서
        #   되읽을 때 정규화 키로 찾는다(sentencepiece 왕복이 문장을 조금 바꿔도 잡히게).
        self._opsd_js_students = set(); self._opsd_js_pool = {}; self._opsd_js_k_of_norm = {}
        self._opsd_js_cur = {}; self._opsd_js_rr = {}
        from opsd_rl import prompt_assign as _PA          # run_rl.sh 가 train/openpi 를 PYTHONPATH 에 넣는다
        _sp = _PA.final_split(); _reg = _PA.load_registry()
        _tasks = list(_sp["_meta"]["tasks"])
        self._opsd_js_tasks = _tasks; self._opsd_js_teacher_of = {}
        for _t in _tasks:
            _spec = _reg[_t]["canon"]["specific"]
            if _spec not in self._opsd_task_of_instr:
                raise RuntimeError(f"[opsd-js] 과제 {_t} 의 정식 specific 이 지시문 맵에 없다: {_spec!r}")
            _k = self._opsd_task_of_instr[_spec]
            self._opsd_js_teacher_of[_t] = _spec
            _pool = [r["text"] for r in _sp[_t]["train"]]
            self._opsd_js_pool[_k] = _pool
            for _s in _pool:
                self._opsd_task_of_instr.setdefault(_s, _k)
                self._opsd_js_students.add(_s)
                self._opsd_js_k_of_norm[self._opsd_mp_norm(_s)] = _k
        print(f"[opsd-js] 다중 학생 켬: 과제 {len(_tasks)} · 학생 풀 {len(self._opsd_js_students)} 문장(과제당 "
              f"{[len(v) for v in self._opsd_js_pool.values()]}) · 교사 = 정식 specific 고정 · env 배분 "
              f"{'6,5,5'} · 시드 {os.environ.get('OPSD_JS_SEED', '20260922')}", flush=True)
        self._opsd_tw_validate()      # 정의역 검사 + 설정 한 줄. 메서드로 뺀 이유: 실제 클래스 인스턴스로 단위시험하기 위해

    def _opsd_gap_all(self) -> torch.Tensor:
        """롤아웃 전체의 d(s_t) [T, B] — 학생 가중치로 specific 프롬프트 logprob 을 한 번 더 구해 vague(prev_logprobs)와 비교.
        forward_inputs 는 [T, B, ...] 이므로 T·B 로 펴서 micro 크기로 잘라 돈다(no_grad). 1 update-epoch forward 비용."""
        rb = self.rollout_batch
        fi = rb["forward_inputs"]; plp = rb["prev_logprobs"]                 # plp [T, B, 15, 8]
        T, B = plp.shape[0], plp.shape[1]; N = T * B
        flat = {k: (v.reshape(N, *v.shape[2:]) if torch.is_tensor(v) and v.dim() >= 2 and v.shape[0] == T and v.shape[1] == B else v)
                for k, v in fi.items()}
        tt, tm, hit = self._opsd_teacher_tokens(flat["tokenized_prompt"], flat["tokenized_prompt_mask"])
        plp_f = plp.reshape(N, -1)
        # 회차 단위 rollout_batch 는 CPU 에 있을 수 있다 — 모델(compute_logprobs 경로)은 chains.device 를 기준으로 움직이므로
        # 여기서 GPU 로 올려야 한다. 안 올리면 FSDP 모델이 CPU 텐서를 받아 실패(→ shaping 조용히 꺼짐)한다.
        dev = Worker.torch_platform.current_device()
        # ⚠ self.micro_batch_size 는 이 클래스 속성이 아니다(2026-09-11 15:26 실측: AttributeError → shaping 이 조용히 꺼졌다). cfg 에서 읽는다.
        mb = max(1, int(self.cfg.actor.micro_batch_size)); d = torch.zeros(N, dtype=torch.float32, device=dev)
        for i in range(0, N, mb):
            sl = slice(i, min(N, i + mb))
            sub = {k: (v[sl].to(dev) if torch.is_tensor(v) and v.shape[0] == N else (v.to(dev) if torch.is_tensor(v) else v))
                   for k, v in flat.items()}
            sub["tokenized_prompt"], sub["tokenized_prompt_mask"] = tt[sl].to(dev), tm[sl].to(dev)
            with torch.no_grad(), self.amp_context:
                o = self.model(forward_inputs=sub, compute_logprobs=True, compute_entropy=False,
                               compute_values=False, use_cache=False)
            lp = o["logprobs"].reshape(sl.stop - sl.start, -1).float()
            d[sl] = (lp - plp_f[sl].to(lp.device).float()).abs().mean(-1) * hit[sl].to(lp.device).float()
        return d.reshape(T, B).to(plp.device)

    def _opsd_shape_rewards(self, rewards: torch.Tensor, dones: torch.Tensor, lam: float, gamma: float) -> torch.Tensor:
        """청크 마지막 스텝 보상에 잠재차이 F_t 를 더한다. rewards [T, B, C], dones [T+1, B, C]."""
        d = self._opsd_gap_all()                                              # [T, B]
        dn = (d - d.mean()) / (d.std() + 1e-6)
        phi = -dn                                                             # 격차 작을수록 잠재 높음
        T, B = phi.shape
        done_t = dones[:T].reshape(T, B, -1).amax(-1).to(phi.device, phi.dtype)   # 청크 t 에서 종료?
        phi_next = torch.cat([phi[1:], torch.zeros_like(phi[:1])], 0)         # Φ(s_T) := 0
        F = lam * (gamma * phi_next * (1.0 - done_t) - phi)                   # [T, B]
        # 태스크별 게이트 w_k(b) — PPO 로 넘어간 태스크에선 shaping 도 함께 줄인다(gap-critic 과 같은 규약)
        wv = torch.ones(B, dtype=F.dtype, device=F.device)
        F = F * wv[None, :]
        out = rewards.clone(); out[:, :, -1] = out[:, :, -1] + F.to(out.device, out.dtype)
        self._opsd_shape_n = getattr(self, "_opsd_shape_n", 0) + 1
        print(f"[opsd-shape] #{self._opsd_shape_n} λ={lam} d 평균 {float(d.mean()):.4f} std {float(d.std()):.4f} "
              f"|F| 평균 {float(F.abs().mean()):.4f} 최대 {float(F.abs().max()):.4f} 에피소드 합 평균 {float(F.sum(0).mean()):.4f} "
              f"w̄={float(wv.mean()):.3f} 원보상 합 평균 {float(rewards.sum((0,2)).mean()):.3f}", flush=True)
        return out

    # ── 진행도 가중 · 태스크별 행동 격차 (2026-09-07 사용자 지시) ─────────────────────
    #   "후반 75% 만 teacher guide" + "PPO 로 넘어가는 기준을 teacher-student gap 과
    #    teacher 승률 초과로" 두 가지를 위한 보조 함수들.
    def _opsd_phase_weight(self, micro_batch, ref: torch.Tensor):
        """표본별 진행도 가중 [B]. φ < OPSD_BC_PHI_MIN 이면 0, 그 위는 1 (램프 폭 OPSD_BC_PHI_RAMP)."""
        try:
            return None
        except Exception as _e:
            print(f"[opsd-phase] ⚠ 진행도 가중 실패(무시): {_e}", flush=True)
            return None

    def _opsd_accum_task_bc(self, bcs: torch.Tensor, phw):
        """태스크별 BC 손실 누적 — 교사-학생 **행동 격차**의 대리값. 추가 계산 비용 없음."""
        try:
            return
        except Exception as _e:
            print(f"[opsd-task] ⚠ 태스크별 BC 누적 실패(무시): {_e}", flush=True)

    def _opsd_accum_task_gap(self, forward_inputs, a_T):
        """교사↔학생 **행동 격차** 누적 (2026-09-14 08:5x 사용자 요청 "task 별 transition 시점을 teacher↔student gap 기준으로").
        g_i = mean|a_S − a_T| (정규화 행동 공간, [:H,:Dd]). a_S = chains[:, −1](롤아웃이 남긴 학생 최종 디노이즈 행동, SDE 노이즈 포함).
        chains 가 비정상(|a_S|≈0)이면 forward_inputs["actions"] 로 폴백. 추가 forward 없음(a_T 는 BC 가 이미 계산)."""
        try:
            return
        except Exception as _e:
            if not getattr(self, "_opsd_gap_acc_warned", False):
                self._opsd_gap_acc_warned = True; print(f"[opsd-gapgate] ⚠ 격차 누적 실패(무시): {_e}", flush=True)


    # ═══════════════════════════════════════════════════════════════════════════
    #  joint 자기증류 — **w 없음** (2026-09-17 사용자 지시)
    #    "w 를 아예 떼고 opsd + ppo_vague + ppo_specific 을 통째로 같이 학습. teacher 와 student 가 동일한 base 모델에서
    #     joint 하게 PPO 로 학습되고, opsd 는 뭐가 더 teacher(성능이 좋은지)에 따라 gradient backprop 을 막는 정도 — task wise."
    #
    #    L = L_PPO(전 표본, advantage 가중 없음)  +  λ·L_SD                      (λ = OPSD_INLOOP, 기본 1.0)
    #    L_SD,i = ‖ v_θ(x_t, t | s_i, P_S(k_i)) − u(a_T,i) ‖²,   a_T,i = sg[ π_θ(s_i | P_T(k_i)) ]
    #      P_T(k) = 과제 k 에서 **성공률이 더 높은 지시문 유형**(vague/specific)의 문장 = 교사 프롬프트 (stop-grad 쪽)
    #      P_S(k) = 다른 쪽 = 학생 프롬프트 (그래디언트가 흐르는 쪽)
    #    교사·학생은 같은 θ 다. 차이는 stop-gradient 의 위치뿐이고, 그 위치를 과제별 성공률 우위가 정한다.
    #    롤아웃은 인스턴스 절반 vague / 절반 specific (env instruction_type=mixed) → PPO 가 두 조건을 **둘 다** 직접 올린다.
    #    노브: OPSD_JOINT_SELF=1 (켬) · OPSD_JOINT_P_EMA(기본 0.5) · OPSD_JOINT_MARGIN(방향 전환 히스테리시스, 기본 0)
    #    맵:   OPSD_SF_INSTR_MAP(vague→specific) + OPSD_SF_STUDENT_MAP(specific→vague). 후자가 없으면 전자를 뒤집어 쓴다.
    #    ⚠ 2026-09-02 자기증류 발산 기록(0.306→0.0497)이 있다. 그때와 다른 점 셋: (1) PPO 가중이 항상 1 (w 로 눌리지 않음)
    #      (2) specific 조건도 PPO 로 직접 오른다 (3) 방향이 과제별 실측 우위로 정해진다. 터지는지 보는 것 자체가 실험이다 —
    #      판정 규칙은 analysis/judge_blowup.py 에 미리 박아 뒀다.
    # ═══════════════════════════════════════════════════════════════════════════
    def _ortho_mixer(self):
        """OPSD_ORTHO 모드의 그래디언트 믹서(꺼져 있으면 None). 회차 간 재사용한다(로그 카운터 유지).

        ⚠ OPSD_SEQ_UPDATE 와 **같이 켤 수 없다**. 둘 다 두 패스를 돌지만 스텝 규약이 다르다
          (SEQ=전역배치당 2 스텝 / ORTHO=1 스텝). 조용히 한쪽이 이기면 팔 정의의 lr 규약이
          어긋난 채로 돈다 — 이 코드베이스가 그 사고를 두 번 겪었으므로 기동을 거부한다.
        """
        if not hasattr(self, "_ortho_mixer_obj"):
            from rlinf.algorithms.ortho_grad import OrthoGradMixer

            self._ortho_mixer_obj = OrthoGradMixer.from_env()
            if self._ortho_mixer_obj is not None:
                raise RuntimeError(
                    "[ortho] OPSD_ORTHO 와 OPSD_SEQ_UPDATE 를 같이 켰다. 전역배치당 옵티마이저 "
                    "스텝 수가 서로 다르므로(1 vs 2) lr 규약이 어긋난다 — 하나만 켜라."
                )
        return self._ortho_mixer_obj

    def _opsd_tw_validate(self) -> None:
        """기동 때 정의역을 못박는다 — 조용히 다른 경로(균일 λ · lr 연동)로 새지 않게. 어긋나면 즉시 예외."""
        for _k in ("OPSD_SEQ_UPDATE", "OPSD_DUAL_ADAM", "OPSD_JOINT_SELF", "OPSD_LAMBDA_ADAPT"):
            if os.environ.get(_k, "0") != "1":
                raise OPSDConfigError(f"[opsd-tw] OPSD_LAMBDA_TASKW=1 은 {_k}=1 이어야 한다 (순차 2 스텝 · Adam 분리 · joint 경로 · 적응 켬)")
        print(f"[opsd-tw] 과제별 λ 손실 가중 켬: λ∈[{'1.0'}, {'10.0'}] · 기준(중간) {5.5:.2f} · "
              f"격차 {0.1:.2f} 아래 → 0(그 과제 증류 끊음) · {0.3:.2f} 위 → λmax · 사이 선형 · 앵커 브레이크 r0 {'0.75'} · "
              f"OPSD lr 고정 ×{0.55:.2f} · 올릴 때만 EMA {'0.5'}", flush=True)

    def _opsd_update_lambda_taskwise(self, init: bool = False) -> None:
        """과제별 λ_k 를 다시 정한다 — 회차마다 한 번(_opsd_update_joint_dir 가 _opsd_jp 를 갱신한 **뒤**), 또는 복원 직후(init).
        입력 _opsd_jp 는 all_reduce(SUM) 산물이라 랭크 간 동일 → λ_k 도 동일(FSDP 평균이 깨지지 않는다). 생략 결정은
        그래도 all_reduce(MAX)로 합의한다(init 때는 collective 없음 — 전 랭크가 같은 json 을 읽었다)."""
        _jp = getattr(self, "_opsd_jp", None)
        _names = list(getattr(self, "_opsd_task_names", None) or [])
        if not torch.is_tensor(_jp) or _jp.numel() == 0:
            # 격차를 아직 모른다(첫 회차 전) → 전 과제 기준값(중간). 앵커는 첫 측정에서 잡는다.
            _K = len(_names)
            if _K and getattr(self, "_opsd_lam_task", None) is None:
                self._opsd_lam_task = [5.5] * _K
            self._opsd_lam_eff = 5.5
            self._opsd_skip_sd = False
            return
        _K = int(_jp.shape[0])
        _prev = getattr(self, "_opsd_lam_task", None)
        if _prev is not None and len(_prev) != _K:
            _prev = None
        _anc = getattr(self, "_opsd_tw_anchor", None)
        if _anc is not None and len(_anc) != _K:
            _anc = None
        if init and _prev is not None and _anc is not None:
            # 이 팔 자신의 ckpt 에서 재개 — λ_k·앵커가 이미 들어 있다. 다시 계산하지 않고 생략 결정만 맞춘다.
            self._opsd_lam_eff = float(sum(_prev) / _K)
            self._opsd_skip_sd = all(float(x) <= 0.0 for x in _prev)
            return
        _anc = list(_anc) if _anc is not None else [0.0] * _K
        _lam, _rows = [], []
        for k in range(_K):
            _T = float(_jp[k, 1]); _S = float(_jp[k, 0])
            _Tok = _T == _T; _Sok = _S == _S
            if _Tok:
                _anc[k] = max(float(_anc[k]), _T)
            if not (_Tok and _Sok):
                _gap, _lg, _b = float("nan"), 0.0, 0.0        # 못 재면 증류하지 않는다 — 판단 근거가 없다
            else:
                _gap = _T - _S
                if _gap < 0.1:
                    _lg = 0.0
                else:
                    _u = min(1.0, (_gap - 0.1) / 0.19999999999999998)
                    _lg = 1.0 + 9.0 * _u
                _r = (_T / _anc[k]) if _anc[k] > 0.0 else 1.0
                _b = min(1.0, max(0.0, (_r - 0.75) / 0.25))
            _l = _lg * _b
            if (not init) and _prev is not None and _l > float(_prev[k]):
                _l = float(_prev[k]) + 0.5 * (_l - float(_prev[k]))      # 올릴 때만 완만 — 내릴 때는 즉시
            _l = round(_l, 6)                                                    # 랭크 간 동일성(입력은 이미 같다)
            _lam.append(_l); _rows.append((_T, _S, _gap, _anc[k], _b, _l))
        self._opsd_tw_anchor = _anc
        self._opsd_lam_task = _lam
        self._opsd_lam_eff = float(sum(_lam) / _K)
        _skip = 1 if all(x <= 0.0 for x in _lam) else 0
        if (not init) and torch.distributed.is_available() and torch.distributed.is_initialized():
            _t = torch.tensor([_skip], dtype=torch.int32, device=Worker.torch_platform.current_device())
            torch.distributed.all_reduce(_t, op=torch.distributed.ReduceOp.MAX)   # 하나라도 생략이면 전원 생략
            _skip = int(_t.item())
        self._opsd_skip_sd = bool(_skip)
        if len(_names) != _K:
            _names = [f"과제{k}" for k in range(_K)]
        print(f"[opsd-tw] 회차 {int(getattr(self, '_opsd_epoch_n', 0) or 0)}{' (복원 직후)' if init else ''} · "
              f"격차 {0.1:.2f} 아래 0 · {0.3:.2f} 위 λmax {10.0:.0f} · 기준 {5.5:.1f} · 앵커 r0 {0.75:.2f}: "
              + " | ".join(f"{str(_names[k])[:14]} T={r[0]:.3f} S={r[1]:.3f} gap={r[2]:+.3f} anc={r[3]:.3f} b={r[4]:.2f} → λ={r[5]:.2f}"
                           for k, r in enumerate(_rows))
              + f" · 평균 λ {self._opsd_lam_eff:.2f}" + ("  · **OPSD 패스 생략(전 과제 0)**" if _skip else ""), flush=True)

    def _opsd_tw_weights(self, tids: torch.Tensor) -> torch.Tensor:
        """표본별 손실 가중 = λ_{k_i} / λ_mid (기준 과제 = 1.0). 미매칭(k<0)은 0. λ_task 가 아직 없으면 전부 1.0."""
        _lt = getattr(self, "_opsd_lam_task", None)
        if _lt is None or len(_lt) == 0:
            return torch.ones(tids.shape, dtype=torch.float32, device=tids.device)
        _t = torch.tensor([float(x) / 5.5 for x in _lt], dtype=torch.float32, device=tids.device)
        _idx = tids.clamp_min(0).clamp_max(_t.numel() - 1)
        return torch.where(tids >= 0, _t[_idx], torch.zeros((), dtype=torch.float32, device=tids.device))

    def _opsd_ppo_lr_sync(self) -> None:
        """PPO 전용 Adam 의 **기준 lr 을 확정하고, 복원된 배율을 실제 lr 에 반영**한다. 처음 한 번만.

        2026-09-22 21:0x 실측 사고: 회차 5 에서 재개했더니 PPO lr 이 5.0e-6 → 2.5e-6 으로 **절반**이 됐다.
          · ckpt 의 aux state_dict 는 param_groups 의 lr 을 되살리지 않는다 — 복원 뒤 lr 은 build 기본값(2.5e-6)이다.
          · 그런데 게이트의 `_opsd_ppo_lr_scale`(=2.0)은 복원되므로, 옛 코드가 "배율이 이미 반영된 값"으로 보고
            2.0 으로 나눠 기준을 1.25e-6 으로 잡았다. 배율 상한이 2.0 이라 회복도 못 한다.
        고친 규약: 기준(`_opsd_ppo_lr0`)은 **ckpt 에 저장**한다. 없으면 지금 param_groups 값이 곧 기준이고(배율 미적용),
        어느 경우든 여기서 `기준 × 복원 배율`을 param_groups 에 실제로 써 넣는다 — 재개 첫 회차부터 옳은 lr 로 돈다.
        """
        if getattr(self, "_opsd_ppo_lr_synced", False):
            return
        _opt = getattr(self, "optimizer_aux", None)
        if _opt is None:
            return
        self._opsd_ppo_lr_synced = True
        _b0 = getattr(self, "_opsd_ppo_lr0", None)
        if _b0 is None:
            _b0 = [float(g["lr"]) for g in _opt.param_groups]          # 첫 실행: 지금 값이 기준
            self._opsd_ppo_lr0 = _b0
            _src = "build"
        else:
            _b0 = [float(x) for x in _b0]; self._opsd_ppo_lr0 = _b0
            _src = "ckpt 복원"
        _sc = float(getattr(self, "_opsd_ppo_lr_scale", 1.0) or 1.0)
        for _g, _b in zip(_opt.param_groups, _b0):
            _g["lr"] = _b * _sc
        print(f"[opsd-ppolr] 기준 lr {_b0[0]:.3e} ({_src}) · 배율 {_sc:.4f} → 실제 {_b0[0] * _sc:.3e}", flush=True)

    def _opsd_update_ppo_lr(self):
        """clip_fraction 을 목표 대역에 유지하도록 **PPO 전용 Adam 의 lr** 을 조인다 (2026-09-19).

        왜 필요한가 (full 런 실측):
          · lr_ppo 가 20 회차 내내 5.000e-06 으로 **한 번도 안 내려갔다** — aux 옵티마이저는
            build 할 때 스케줄러를 붙이지 않았고 optimizer_step_aux() 도 스케줄러를 건드리지 않는다.
            (주 옵티마이저는 코사인으로 2.500→2.450e-6, 20 회차에 2% 만 줄었다.)
          · 가중치 이동량은 lr 로 고정인데(Adam 정규화 + clip_grad 1.0) ratio_abs 가
            0.065 → 0.144 로 2.2 배가 됐다. policy_loss_abs 는 0.35~0.46 으로 평평했으니
            PPO 신호가 세진 게 아니라 **정책이 날카로워져 같은 이동에 logp 가 더 움직인** 것이다.
          · 그 결과 clip_fraction 0.04 → 0.23. clip_ratio 0.2 를 넘긴 표본은 그래디언트가 0 이라
            넷 중 하나가 버려지고 남은 것만 편향되게 정책을 민다. 성능은 clip_fraction 이
            0.13 을 넘긴 회차 10-11 에서 정점을 찍고 무너졌다.

        제어 법칙 — 회차 1~20 실측에서 **clip_fraction ≈ 11.5 · ratio_abs²** 이고 (계수 8.0~11.8),
        ratio_abs 는 lr 에 비례한다. 따라서 목표 cf* 로 가려면

            lr ← lr · sqrt(cf* / cf)

        목표 기본값 0.08 은 회차 1~7 의 건강 구간(0.04~0.09)이다 — 그 구간에서 성능이 꾸준히 올랐다.
        한 회차 변화는 ±25% 로 묶고, 절대값은 초기 lr 의 [0.15, 1.0] 배로 묶는다(올리기만 하다
        발산하는 것을 막는다). 배율은 소수 6 자리로 반올림해 랭크 간 부동소수 차이를 없앤다.
        """
        _opt = getattr(self, "optimizer_aux", None)
        if _opt is None:
            return
        try:
            pass
        except Exception:
            return
        self._opsd_ppo_lr_sync()      # 기준 lr 확정 + 재개된 배율을 실제 lr 에 반영 (2026-09-22)
        _cf = getattr(self, "_opsd_cf_last", None)
        if _cf is None or _cf <= 0:
            return
        _cur = float(getattr(self, "_opsd_ppo_lr_scale", 1.0) or 1.0)
        _want = _cur * ((0.08 / _cf) ** 0.5)
        _want = min(max(_want, _cur / 1.25), _cur * 1.25)     # 한 회차 ±25%
        _want = min(max(_want, 0.15), 2.0)                        # 절대 범위
        _want = round(_want, 6)                                  # 랭크 간 동일성
        self._opsd_ppo_lr_scale = _want
        for _g, _b in zip(_opt.param_groups, self._opsd_ppo_lr0):
            _g["lr"] = _b * _want
        print(f"[opsd-ppolr] clip_fraction {_cf:.4f} (목표 {0.08:.3f}) → PPO lr 배율 {_want:.4f} "
              f"= {self._opsd_ppo_lr0[0] * _want:.3e} (기준 {self._opsd_ppo_lr0[0]:.3e})", flush=True)

    def _opsd_update_lambda(self):
        """회차마다 한 번, 점수와 최고점으로 λ 를 다시 정한다. micro 마다 부르지 않는다.
        점수(_opsd_ratchet_score)는 all_reduce(SUM) 산물인 p_EMA 에서 나오므로 랭크 간 동일하다 -
        λ 가 랭크마다 갈리면 그래디언트 스케일이 어긋나 FSDP 평균이 망가진다."""
        self._opsd_update_lambda_taskwise()
        return

    def _opsd_joint_teacher(self, forward_inputs, jp):
        """joint 의 교사 a_T. 기본은 **살아있는 자기 자신**, OPSD_TEACHER_RATCHET=1 이면 **승격된 스냅샷**.
        _opsd_frozen_teacher() 가 둘을 가려 준다(LIVE=1 이면 _opsd_live_teacher 를, 아니면 동결 bf16 사본을 돌려준다).
        래칫이면 교사가 승격 사이에 고정이므로 a_T 캐시(OPSD_TEACHER_CACHE=1)를 다시 켤 수 있다."""
        _kw = dict(forward_inputs=forward_inputs, opsd_teacher_action=True,
                   teacher_lang_tokens=jp["teacher_tokens"], teacher_lang_masks=jp["teacher_masks"],
                   num_steps=10)
        # ── 교사 bf16 자체 검증을 살린다 (2026-09-18 02:5x). _opsd_live_teacher 는 bf16/fp32 상대차를 첫 2회 찍게
        #   돼 있는데(`[opsd-tbf16]`), 그 비교는 **teacher_noise 가 주어질 때만** 성립한다 — 안 주면 두 실행이 서로
        #   다른 x~N(0,I) 를 뽑아 비교가 무의미하기 때문이다. joint 경로는 그동안 노이즈를 안 넘겨 검사가 죽어 있었다.
        #   그래서 첫 2회만 고정 노이즈를 준다. 전체 micro 의 2/120 이고, 바뀌는 것은 표본 하나의 시작 노이즈뿐이다.
        #   ⚠ 이 수치는 **학생 logprob 경로([opsd-bf16])와 다른 계산**이다. 교사 a_T 는 10스텝 flow-matching 적분이라
        #     오차가 스텝마다 누적될 수 있다 — 학생 쪽 0.03~0.04% 를 교사에 그대로 옮겨 쓰면 안 된다.
        _tn = int(getattr(self, "_opsd_jt_n", 0)) + 1
        self._opsd_jt_n = _tn
        if _tn <= 2:
            try:
                _c = forward_inputs["chains"][:, 0]
                _g = torch.Generator(device=_c.device); _g.manual_seed(1234 + _tn)
                _kw["teacher_noise"] = torch.randn(_c.shape, generator=_g, device=_c.device, dtype=_c.dtype)
            except Exception as _e:
                print(f"[opsd-tbf16] 고정 노이즈 생성 실패(검사 생략): {_e}", flush=True)
        _tm = self._opsd_frozen_teacher()
        with torch.no_grad():
            return _tm(**_kw)

    @staticmethod
    def _opsd_mp_norm(s: str) -> str:
        import re as _re
        s = _re.sub(r"\s+", " ", (s or "").strip().lower())
        return s.rstrip(".").strip()

    def _opsd_teacher_now(self) -> dict:
        """지금 각 과제의 교사 문장 — 체크포인트 저장 때 같이 남긴다."""
        out = {}
        for k, t in enumerate([]):
            f = (int(self._opsd_mp_t3c_teacher[k]) if torch.is_tensor(None)
                 else -1)
            if f >= 0:
                out[t] = self._mp_flat_sent[f]
        return out

    def _opsd_collapse_check(self, ep: int, seen, teacher_rate=None) -> None:
        """프롬프트 무시 붕괴 감지 (2026-09-21 01:0x, 검문 5 붕괴 3.5% vs base 30.1% 이후).

        왜 필요한가 — **BC 손실이 잘 내려가는 것이 붕괴의 신호**였다. 증류 목적 "학생 출력 = 교사 출력" 의 자명해가
        "프롬프트를 무시하라" 이고, 그 해에서 BC 는 0 으로 간다. 로그는 그걸 좋은 소식처럼 찍고 있었고 우리는 5 시간
        뒤 게이트에서야 알았다. 두 양을 회차마다 보고, 사람이 아니라 **엔진이** 멈춘다.

          · 교사 슬롯 성공률 — 교사는 외부 기준이 아니라 **같은 가중치**라 붕괴하면 같이 내려간다
            (실측 회차 1 25.0% → 회차 5 15.6%).
          · 언어 민감도 lang_sens = mean|v(·|교사) − v(·|학생)| / mean|v(·|교사)| — 자명해에서 0 으로 간다.

        기준선은 **회차 1**(= base 가중치, 아직 업데이트 전)이다. 판정은 잡음 한 번에 멈추지 않게 **2 회차 연속**을
        요구한다. 전 랭크가 같은 값(둘 다 all_reduce 된 양)을 보므로 결정이 갈려 collective 에서 교착할 일이 없다.
        """
        _dev = Worker.torch_platform.current_device()
        # ── 교사 슬롯 성공률 (seen 은 _opsd_mp_after_stats 가 all_reduce 해 둔 문장별 (flat, s, n))
        _ts = _tn = 0
        _teach = set()
        for f, sc, nc in (seen or []):
            if int(f) in _teach:
                _ts += int(sc); _tn += int(nc)
        _tr = (_ts / _tn) if _tn else float("nan")
        if teacher_rate is not None:                       # joint 다중 학생 경로: 회차 교사 성공률을 호출자가 준다 (all_reduce 산물)
            _tr = float(teacher_rate); _ts, _tn = -1, -1
        # ── 언어 민감도 (랭크별 버퍼 → 전역 평균)
        _buf = getattr(self, "_opsd_lang_sens_buf", [])
        _v = torch.tensor([float(sum(_buf)), float(len(_buf))], dtype=torch.float32, device=_dev)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(_v, op=torch.distributed.ReduceOp.SUM)
        _ls = float(_v[0] / _v[1]) if float(_v[1]) > 0 else float("nan")
        self._opsd_lang_sens_buf = []
        # ── 기준선 = 회차 1
        if getattr(self, "_opsd_guard_base_tr", None) is None and _tr == _tr:
            self._opsd_guard_base_tr = _tr
        if getattr(self, "_opsd_guard_base_ls", None) is None and _ls == _ls:
            self._opsd_guard_base_ls = _ls
        _b_tr = getattr(self, "_opsd_guard_base_tr", None); _b_ls = getattr(self, "_opsd_guard_base_ls", None)
        _bad = []
        if _b_tr and _tr == _tr and _tr < 0.5 * _b_tr:
            _bad.append(f"교사 슬롯 {100*_tr:.1f}% < {0.5:.2f}×회차1({100*_b_tr:.1f}%)")
        if _b_ls and _ls == _ls and _ls < 0.35 * _b_ls:
            _bad.append(f"언어 민감도 {_ls:.4f} < {0.35:.2f}×회차1({_b_ls:.4f})")
        _run = int(getattr(self, "_opsd_guard_run", 0)) + 1 if _bad else 0
        self._opsd_guard_run = _run
        print(f"[opsd-guard] 회차 {ep} · 교사 " + (f"슬롯 {_ts}/{_tn}" if _tn != -1 else f"성공률 {100 * _tr:.1f}%")
              + (f" ({100*_tr:.1f}%, 회차1 {100*_b_tr:.1f}%)" if _b_tr else "")
              + f" · 언어민감도 {_ls:.4f}" + (f" (회차1 {_b_ls:.4f})" if _b_ls else "")
              + (f" · ⚠ {' / '.join(_bad)} [{_run}회 연속]" if _bad else " · 정상"), flush=True)
        if _run >= 2:
            _msg = (f"[opsd-guard] ❌ **붕괴 판정** 회차 {ep} — {' / '.join(_bad)} ({_run} 회차 연속).\n"
                    f"   증류가 '프롬프트를 무시하라' 자명해로 가고 있다. 더 돌려도 회복되지 않으므로 여기서 멈춘다.\n"
                    f"   (끄려면 OPSD_COLLAPSE_GUARD=0 · 임계는 OPSD_GUARD_TEACHER_FRAC / OPSD_GUARD_LANG_FRAC)")
            print(_msg, flush=True)
            try:
                _mk = os.environ.get("OPSD_GUARD_MARKER", "")
                if _mk:
                    with open(_mk, "w", encoding="utf-8") as _fh:
                        _fh.write(f"collapse epoch={ep} {' / '.join(_bad)}\n")
            except Exception:
                pass
            raise OPSDCollapse(_msg)

    # ⚠ 순서가 의미를 갖는다 (첫 일치로 배정). vision_tower 아래는 base·LoRA 모두 동결이므로 vlm_base 로 묶는다 —
    #   분리해 두지 않으면 "기타" 로 빠져 분해표가 오해를 부른다 (2026-09-21 13:2x 시험이 잡았다).
    _GRAD_GROUPS = (("vlm_lora",      lambda n: "lora" in n.lower() and "vision_tower" not in n and "gemma_expert" not in n),
                    ("vlm_base",      lambda n: "paligemma" in n and "gemma_expert" not in n),
                    ("action_expert", lambda n: "gemma_expert" in n),
                    ("action_head",   lambda n: any(x in n for x in ("action_in_proj", "action_out_proj",
                                                                     "state_proj", "time_mlp"))),
                    ("value_head",    lambda n: "value_head" in n))

    def _opsd_role_mask(self, which: str) -> tuple:
        """역할 분리 (OPSD_ROLE_SPLIT, 2026-09-21 13:2x 사용자 지시 "opsd 는 vlm 을, ppo 는 action expert 를").

        `which` 패스가 **업데이트해도 되는** 파라미터만 남기고 나머지 .grad 를 0 으로 만든다.
        돌려주는 값은 (지운 파라미터 수, 지운 |grad|²의 합) — 로그용.

        모드:
          opsd_vlm     — OPSD → VLM LoRA 만        · PPO → action expert + head (+ critic)
          opsd_expert  — OPSD → action expert+head · PPO → VLM LoRA        (+ critic)
          off          — 아무것도 안 함

        ⚠ **`value_head` 는 모드와 무관하게 항상 PPO 쪽이다.** OPSD 의 BC 손실에는 V 가 없어
          value_head 그래디언트가 **정확히 0** 이다(2026-09-21 15:4x 실측, 표본 3개 전부 0.0000).
          critic 을 OPSD 쪽에 두면 영원히 학습되지 않아 어드밴티지·리턴이 통째로 망가진다.

        ⚠ Adam 은 grad 가 0 이어도 **모멘텀으로 움직인다.** 다만 두 패스가 서로 다른 옵티마이저를 쓰고
          마스킹이 **처음부터 일관되게** 걸리면 그 옵티마이저의 m·v 가 해당 파라미터에서 0 으로 유지되므로
          실제 이동이 없다. 런 도중에 켜면 기존 모멘텀이 ~10 스텝 동안 남아 샌다 → **새 런에서만 켠다.**
        """
        mode = 'off'
        if mode in ("", "off", "0"):
            return (0, 0.0)
        if mode not in ("opsd_vlm", "opsd_expert"):
            raise RuntimeError(f"OPSD_ROLE_SPLIT={mode!r} 는 off|opsd_vlm|opsd_expert 만 된다")
        critic = ("value_head",)                   # 항상 PPO — 위 ⚠ 참조
        if which == "opsd":
            keep = ('vlm_lora',) if mode == "opsd_vlm" else ('action_expert', 'action_head')
        else:
            keep = (('action_expert', 'action_head') if mode == "opsd_vlm" else ('vlm_lora',)) + critic
        _fns = {g: f for g, f in self._GRAD_GROUPS}
        _n = 0; _sq = 0.0
        with torch.no_grad():
            for _name, _p in self.model.named_parameters():
                if _p.grad is None:
                    continue
                _g = next((g for g, f in self._GRAD_GROUPS if f(_name)), "기타")
                if _g in keep:
                    continue
                _sq += float((_p.grad.detach().float() ** 2).sum()); _n += 1
                _p.grad.zero_()
        return (_n, _sq ** 0.5)

    def _opsd_seq_step(self, train_micro_batch, metrics) -> None:
        """순차 갱신 (OPSD_SEQ_UPDATE=1, 2026-09-17 사용자 제안) — 전역배치 하나: PPO 패스 → 스텝 → OPSD 패스(a_T 는 스텝 뒤 가중치) → 스텝.
        OPSD_DUAL_ADAM=1 이면 PPO 스텝은 PPO 전용 Adam. 전역배치당 옵티마이저 스텝 1 → 2.

        **OPSD_ONE_STEP=1** (2026-09-20 20:2x, 사용자 지시 "grpo + opsd 두 개가 한 optimizer 로"):
          두 패스의 그래디언트를 **누적**해 스텝을 **한 번** 밟는다 → g = g_PPO + λ·g_OPSD, λ 는 손실에 곱한다(_opsd_lambda).
          · 수학적으로 L_PPO + λ·L_OPSD 를 한 번 backward 한 것과 같다. 메모리는 순차 패스 그대로(그래프 하나씩).
          · Adam 이 **합**을 정규화하므로 λ 가 방향(두 신호의 몫)을 정한다 — 분리 Adam 에서 λ 가 무력했던 것과 반대다.
            (jointall 실측: λ=10 이면 BC 기여가 PPO 와 같은 자릿수. v9 실측 |g_PPO|≈3.9, |g_OPSD|≈0.15 → λ=10 이면 ≈0.4:1.)
          · a_T 는 스텝 **전** 가중치다(순차의 "스텝 뒤 목표"는 스텝이 하나면 성립하지 않는다).
          · 그래디언트 동기화(FSDP all-reduce)는 **마지막 패스의 마지막 micro 에서 한 번만** — PPO 패스는 전부 no_sync.
            (OPSD 패스를 건너뛰면(_opsd_skip_sd) PPO 패스의 마지막 micro 가 동기화한다.) 이것이 표준 누적 패턴이다.
          ⚠ 두 스텝을 같은 Adam 으로 따로 밟는 것(DUAL_ADAM=0·ONE_STEP=0)은 하지 않는다 — v 가 공유 EMA 라 큰 쪽이 작은 쪽을
            지운다(저장소 실측 이동량 몫 3~5% vs 95~97%). 합산 한 스텝에는 그 문제가 없다.
          ⚠ OPSD_LAMBDA_ON_LR=1 · OPSD_DUAL_ADAM=1 과 같이 켤 수 없다 — 켜져 있으면 여기서 즉시 죽는다(조용히 틀리지 않게).
        """
        _ga = self.gradient_accumulation
        _skip = bool(getattr(self, "_opsd_skip_sd", False))
        self.optimizer.zero_grad()
        for idx, batch in enumerate(train_micro_batch):
            # ONE_STEP: OPSD 패스가 뒤따르면 PPO 패스는 동기화하지 않는다(누적). 건너뛰면 여기 마지막이 동기화.
            _last = (idx + 1) == _ga and True
            self.train_micro_batch(micro_batch=batch, metrics=metrics, is_last=_last, phase="ppo")
        self._opsd_gb_n = int(getattr(self, "_opsd_gb_n", 0)) + 1
        _rm1 = self._opsd_role_mask("ppo")     # 역할 분리 — PPO 가 건드리면 안 되는 쪽의 grad 를 0 으로
        if getattr(self, "optimizer_aux", None) is not None:
            # ── PPO 스텝: OPSD_DUAL_ADAM=1 이면 **PPO 전용 Adam** 으로 간다.
            #   같은 옵티마이저를 쓰면 v 가 공유 EMA 라 PPO 가 OPSD 크기로 나눠진다 (실측 이동량 몫 3~5% vs 95~97%).
            self._opsd_ppo_lr_sync()      # 재개 첫 스텝부터 옳은 lr 로 (제어기는 회차 끝에만 돈다)
            _gn1, _lr1 = self.optimizer_step_aux()
        else:
            _gn1, _lr1 = self.optimizer_step()
        # ── OPSD 패스 생략 (OPSD_LAMBDA_SKIP_GAP): 교사·학생 SR 격차가 임계 아래면 두 번째 패스를 통째로 건너뛴다.
        #   플래그는 _opsd_update_lambda 가 all_reduce(MAX)로 합의해 둔 값이다 — 랭크가 갈리면 collective 에서 교착한다.
        _gn2 = 0.0; _rm2 = (0, 0.0)          # ⚠ 아래 덤프가 참조한다 — 분기에서만 정의하면 NameError 가 난다
        if _skip:
            for idx in range(len(train_micro_batch)):
                train_micro_batch[idx] = None
        else:
            self.optimizer.zero_grad()
            for idx, batch in enumerate(train_micro_batch):
                self.train_micro_batch(micro_batch=batch, metrics=metrics, is_last=(idx + 1) == _ga, phase="opsd")
                train_micro_batch[idx] = None
            # ── λ 를 lr 에 거는 경로 (OPSD_LAMBDA_ON_LR=1). 손실 쪽은 1 이므로 이중 계산이 아니다.
            #   λref(OPSD_LAMBDA_LR_REF, 기본 = λmax)에서 배율 1 이 되게 맞춰, λ=λmax 일 때 종전 lr 과 같아진다.
            _lam_saved = None
            _lam_saved = [g["lr"] for g in self.optimizer.param_groups]
            for _g in self.optimizer.param_groups:
                _g["lr"] = _g["lr"] * 0.55
            append_to_dict(metrics, {"actor/opsd_lr_mult": 0.55})
            _rm2 = self._opsd_role_mask("opsd")   # 역할 분리 — OPSD 가 건드리면 안 되는 쪽의 grad 를 0 으로
            if _rm1[0] or _rm2[0]:
                _n = int(getattr(self, "_opsd_rolesplit_n", 0)) + 1; self._opsd_rolesplit_n = _n
                if _n <= 2 or _n % 40 == 0:
                    print(f"[opsd-rolesplit] {None} · #{_n} "
                          f"PPO 에서 지운 텐서 {_rm1[0]} (|g| {_rm1[1]:.4f}) · "
                          f"OPSD 에서 지운 텐서 {_rm2[0]} (|g| {_rm2[1]:.4f})", flush=True)
            _gn2, _lr2 = self.optimizer_step()
            if _lam_saved is not None:
                for _g, _lr0 in zip(self.optimizer.param_groups, _lam_saved):
                    _g["lr"] = _lr0
        append_to_dict(metrics, {"actor/grad_norm": _gn1, "actor/grad_norm_opsd": _gn2, "actor/lr": _lr1[0]})
        if getattr(self, "optimizer_aux", None) is not None:
            # 두 lr 을 나눠 남긴다 — 하나로 뭉치면 어느 쪽 스텝인지 못 가른다
            append_to_dict(metrics, {"actor/lr_ppo": _lr1[0], "actor/lr_opsd": self.optimizer.param_groups[0]["lr"]})
        None

    def _opsd_js_pick_student(self, k: int, fallback: str) -> str:
        """교사 롤아웃 표본의 학생 문장 — 이 회차 롤아웃에 실제로 있던 학생(과제 k)을 round-robin. 없으면 풀에서, 그것도 없으면 fallback."""
        _cur = list((getattr(self, "_opsd_js_cur", {}) or {}).get(int(k), []) or [])
        if not _cur:
            _cur = list((getattr(self, "_opsd_js_pool", {}) or {}).get(int(k), []) or [])
        if not _cur:
            return fallback
        _i = int(self._opsd_js_rr.get(int(k), 0))
        self._opsd_js_rr[int(k)] = _i + 1
        return _cur[_i % len(_cur)]

    def _opsd_js_collect(self, tok0: torch.Tensor, mk0: torch.Tensor):
        """이 회차 롤아웃에 실제로 쓰인 학생 문장을 과제별로 모은다 — **전 랭크 합집합**(한 랭크가 어느 과제의 학생 인스턴스를
        하나도 안 들고 있을 수 있다). all_gather_object 는 collective 라 전 랭크가 같은 자리에서 부른다."""
        _loc = {}
        for (_text, _instr, _k, _it) in self._opsd_joint_rows(tok0, mk0):
            if _instr is not None and _it == 0 and _k >= 0 and self._opsd_js_k_of_norm.get(self._opsd_mp_norm(_instr), -1) == _k:
                _loc.setdefault(int(_k), set()).add(_instr)
        _all = [_loc]
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            _all = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(_all, _loc)
        _cur = {}
        for _d in _all:
            for _k, _ss in (_d or {}).items():
                _cur.setdefault(int(_k), set()).update(_ss)
        self._opsd_js_cur = {k: sorted(v) for k, v in _cur.items()}
        self._opsd_js_rr = {}
        _K = len(self._opsd_task_names)
        _miss = [self._opsd_task_names[k][:18] for k in range(_K) if len(self._opsd_js_cur.get(k, [])) == 0]
        print("[opsd-js] 이 회차 학생(실측): " + " | ".join(
            f"{self._opsd_task_names[k][:14]}: {len(self._opsd_js_cur.get(k, []))}명 "
            + " / ".join(x[:22] for x in self._opsd_js_cur.get(k, [])) for k in range(_K))
            + (f" · ⚠ 학생 없는 과제 {_miss} → 풀에서 뽑는다" if _miss else "")
            + ("" if all(len(self._opsd_js_cur.get(k, [])) == 3 for k in range(_K)) else f" · ⚠ 과제당 {3}명이 아니다"), flush=True)

    def _opsd_js_write_assign(self, epoch: int):
        """다음 회차 배정을 파일로 (rank 0). 규칙은 opsd_rl/prompt_assign.js_assign 한 곳 — 런처의 회차 1 부트스트랩과 같은 함수."""
        if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        from opsd_rl import prompt_assign as _PA
        _sp = _PA.final_split(); _tasks = list(self._opsd_js_tasks); _K = len(_tasks)
        _n = 3
        _split = tuple(int(x) for x in ['6', '5', '5'])
        _seed = int(os.environ.get("OPSD_JS_SEED", "20260922") or 20260922)
        _a = _PA.js_assign(_sp, _tasks, 8, 16, _K, int(epoch), self._opsd_js_teacher_of, n_students=_n, env_split=_split, seed=_seed)
        _bad = _PA.js_check(_a, _sp, _tasks, _K, 16, self._opsd_js_teacher_of, n_students=_n, env_split=_split)
        if _bad:
            raise RuntimeError("[opsd-js] 배정 검사 실패: " + " / ".join(_bad))
        _PA.write(int(epoch), _a)
        print(f"[opsd-js] 롤아웃 회차 {int(epoch)} 배정 → " + " | ".join(
            f"{_tasks[k][:10]} 학생=" + " / ".join(sorted({x[:20] for x in _a[k + _K]})) for k in range(_K)), flush=True)

    def _opsd_joint_fuse_ok(self) -> bool:
        """joint 자기증류에서 **학생 BC 를 PPO forward 에 얹을 수 있는가** (2026-09-17, 속도만).

        얹을 수 있는 표본은 **학생 프롬프트가 롤아웃 프롬프트와 같은 것**뿐이다. joint 는 과제별로 교사/학생 방향이 갈리므로
        롤아웃이 학생 유형인 표본(≈절반)은 PPO forward 의 prefix 가 곧 학생 prefix다 → 결합 forward 의 S2 블록(BC suffix)으로
        같이 계산한다. 마스크가 S1↔S2 를 분리하므로 PPO logprob 은 한 글자도 안 바뀐다(get_suffix_out_joint 주석).
        나머지 표본만 분리 forward 로 남긴다 → 학생 prefix 통과가 그만큼 준다.
        OPSD_JOINT_FUSE=0 이면 전부 분리(종전 동작)."""
        try:
            _c = self.model.config
            return bool(getattr(_c, "train_joint_forward", False)) and not bool(getattr(_c, "joint_logprob", False))
        except Exception:
            return False

    def _opsd_joint_maps(self):
        """(vague→specific, specific→vague). 학생 맵(OPSD_SF_STUDENT_MAP)이 비어 있으면 교사 맵을 뒤집어 만든다."""
        self._opsd_sf_init()
        v2s = self._opsd_imap
        s2v = dict(getattr(self, "_opsd_stumap", {}) or {})
        if not s2v:
            for _v, _s in v2s.items():
                s2v.setdefault(_s, _v)
        return v2s, s2v

    def _opsd_joint_rows(self, tok: torch.Tensor, mask: torch.Tensor):
        """프롬프트 토큰 [B,L] → 행별 (전체 텍스트, 지시문, 태스크 id, 유형 0=vague/1=specific/−1 미매칭). 디코드 1회."""
        v2s, s2v = self._opsd_joint_maps()
        sp = self._opsd_sp
        tl = tok.detach().cpu().tolist()
        ml = mask.detach().cpu().to(torch.bool).tolist()
        out = []
        for row, mrow in zip(tl, ml):
            text = sp.decode([int(t) for t, m in zip(row, mrow) if m])
            instr, k, it = None, -1, -1
            if text.startswith("Task: ") and ", State: " in text:
                instr = text[6:text.index(", State: ")]
                k = self._opsd_task_of_instr.get(instr, -1)
                if instr in s2v:
                    it = 1
                elif instr in v2s:
                    it = 0
                else:                      # 다중 학생: 학습 10 풀의 문장 → 학생(0)
                    _kj = self._opsd_js_k_of_norm.get(self._opsd_mp_norm(instr), -1)
                    if _kj >= 0:
                        k, it = _kj, 0
            out.append((text, instr, k, it))
        return out

    def _opsd_joint_itype_ids(self, tok: torch.Tensor, mask: torch.Tensor):
        rows = self._opsd_joint_rows(tok, mask)
        return (torch.tensor([r[2] for r in rows], dtype=torch.long, device=tok.device),
                torch.tensor([r[3] for r in rows], dtype=torch.long, device=tok.device))

    def _opsd_joint_prompts(self, forward_inputs):
        """표본별 (교사 토큰, 학생 토큰, 적중, 태스크 id, 유형).

        과제 k 의 방향 dir_k(_opsd_jdir, 1=specific 이 교사)에 따라 두 문장을 배정한다. 롤아웃 문장이 이미 교사 유형이면
        교사 토큰은 원본 그대로 두고 학생 토큰만 치환한다(반대도 같다). 미매칭 행은 둘 다 원본(적중 False → 손실에서 제외).
        방향이 아직 없으면(첫 회차 전) specific 이 교사다 — 종전 OPSD 와 같은 방향.
        state 는 보존한다(_opsd_teacher_tokens 와 같은 디코드→지시문 치환→재인코드 규약)."""
        tok, mask = forward_inputs["tokenized_prompt"], forward_inputs["tokenized_prompt_mask"]
        v2s, s2v = self._opsd_joint_maps()
        sp = self._opsd_sp
        L = tok.shape[1]
        _dir = getattr(self, "_opsd_jdir", None)
        rows = self._opsd_joint_rows(tok, mask)
        tl = tok.detach().cpu().tolist()
        ml = mask.detach().cpu().to(torch.bool).tolist()
        T_t, T_m, S_t, S_m, hit, tids, its = [], [], [], [], [], [], []

        def enc(sent, text):
            new = "Task: " + sent + text[text.index(", State: "):]
            nt = sp.encode(new, add_bos=True)
            if len(nt) < L:
                return nt + [0] * (L - len(nt)), [True] * len(nt) + [False] * (L - len(nt))
            return nt[:L], [True] * L
        for (text, instr, k, it), row, mrow in zip(rows, tl, ml):
            tids.append(k); its.append(it)
            mb = [bool(x) for x in mrow]
            # 다중 학생: 학습 10 풀의 문장은 v2s 에 없다 — 정규화 키로 학생인지 본다
            _is_js = bool(it == 0 and k >= 0 and instr not in v2s
                          and self._opsd_js_k_of_norm.get(self._opsd_mp_norm(instr), -1) == k)
            if instr is None or it < 0 or (it == 0 and instr not in v2s and not _is_js) or (it == 1 and instr not in s2v):
                T_t.append(row); T_m.append(mb); S_t.append(row); S_m.append(mb); hit.append(False); continue
            if _is_js:
                spec, vag = self._opsd_task_names[k], instr          # 교사 = 정식 specific · 학생 = 자기 문장(롤아웃 그대로)
            else:
                spec = v2s[instr] if it == 0 else instr
                vag = s2v[instr] if it == 1 else instr
                if it == 1 and k >= 0:                        # 교사 롤아웃 표본: 학생 = 그 회차 학생 3 을 돌아가며
                    vag = self._opsd_js_pick_student(k, vag)
            d = 1
            t_sent, s_sent = (spec, vag) if d == 1 else (vag, spec)
            tt, tm = enc(t_sent, text) if t_sent != instr else (row, mb)
            st, sm = enc(s_sent, text) if s_sent != instr else (row, mb)
            T_t.append(tt); T_m.append(tm); S_t.append(st); S_m.append(sm); hit.append(True)
        dev = tok.device
        return dict(teacher_tokens=torch.tensor(T_t, dtype=tok.dtype, device=dev),
                    teacher_masks=torch.tensor(T_m, dtype=mask.dtype, device=dev),
                    student_tokens=torch.tensor(S_t, dtype=tok.dtype, device=dev),
                    student_masks=torch.tensor(S_m, dtype=mask.dtype, device=dev),
                    hit=torch.tensor(hit, dtype=torch.bool, device=dev),
                    tids=torch.tensor(tids, dtype=torch.long, device=dev),
                    itypes=torch.tensor(its, dtype=torch.long, device=dev))

    def _opsd_update_joint_dir(self, succ_env: torch.Tensor):
        """과제 × 지시문유형 성공률 p[k, it] (전 rank 합산 · EMA) → 방향 dir_k = 1[specific 이 교사]. 회차마다 1회.

        성공은 terminations 이고 **+1 보상이 동반된 env 만** 센다(2026-09-12 Bowl 오발화 16/16 사고와 같은 규약, OPSD_SUCC_REQ_REWARD=1).
        방향 전환은 히스테리시스: 지금 교사 쪽이 상대보다 OPSD_JOINT_MARGIN 이상 뒤져야 뒤집고, 같으면 유지, 한쪽이 미관측이면 유지.
        시작 방향은 specific 교사(종전 OPSD)."""
        try:
            _fi = self.rollout_batch.get("forward_inputs", None)
            if _fi is None or "tokenized_prompt" not in _fi:
                return
            _tok, _mk = _fi["tokenized_prompt"], _fi["tokenized_prompt_mask"]
            _B = succ_env.shape[0]
            if _tok.dim() == 3:                      # [T, B, L] → 첫 스텝 (태스크·지시문은 에피소드 내 불변)
                _tok0, _mk0 = _tok[0], _mk[0]
            elif _tok.dim() == 2 and _tok.shape[0] % _B == 0:
                _tok0 = _tok.reshape(-1, _B, _tok.shape[-1])[0]; _mk0 = _mk.reshape(-1, _B, _mk.shape[-1])[0]
            else:
                _tok0, _mk0 = _tok, _mk
            _dev = Worker.torch_platform.current_device()
            _ids, _its = self._opsd_joint_itype_ids(_tok0, _mk0)
            _ids, _its = _ids.to(_dev), _its.to(_dev)
            _K = len(self._opsd_task_names)
            _succ = succ_env.to(_dev).bool()
            _rr0 = self.rollout_batch.get("rewards", None)
            if _rr0 is not None:
                _rr0 = _rr0.reshape(_rr0.shape[0], _B, -1)
                _rh = (_rr0.amax(-1).amax(0) >= 0.5).to(_dev)
                _succ = _succ & _rh
            _cnt = torch.zeros(_K, 2, dtype=torch.float32, device=_dev)
            _suc = torch.zeros(_K, 2, dtype=torch.float32, device=_dev)
            _ok = (_ids >= 0) & (_its >= 0)
            if bool(_ok.any()):
                _flat = _ids[_ok] * 2 + _its[_ok]
                _cnt.view(-1).index_add_(0, _flat, torch.ones(int(_ok.sum()), device=_dev))
                _suc.view(-1).index_add_(0, _flat, _succ[_ok].float())
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(_cnt, op=torch.distributed.ReduceOp.SUM)
                torch.distributed.all_reduce(_suc, op=torch.distributed.ReduceOp.SUM)
            self._opsd_js_collect(_tok0, _mk0)
            # ══════════════════════════════════════════════════════════════════════
            # 전제 가드: joint 자기증류는 **한 배치 안에 두 조건이 다 있어야** 성립한다.
            #   a_T = sg[π(s|P_교사)] 와 학생 π(s|P_학생) 을 같은 관측에서 만들어야 하는데, 어느 과제에
            #   한 조건의 표본이 0 이면 그 과제는 증류가 아니라 **자기 자신을 베끼는 것**이 된다.
            # 2026-09-18 22:0x 사고: 롤아웃 비율 0.75 가 반올림돼 vague 가 **전부 0** 이 됐는데
            #   학습은 오류 없이 계속 돌았다. 로그의 v=nan(0/0) 을 사람이 봐야만 알 수 있었다.
            #   **조용히 잘못 도는 것이 가장 위험하다** — 그래서 엔진이 직접 막는다.
            #   런처 검사로는 못 잡는다: 기동 시점이 아니라 **롤아웃 시점**에 정해지기 때문이다.
            try:
                _c0, _c1 = _cnt[:, 0], _cnt[:, 1]      # vague / specific 표본 수 (과제별)
                _bad = [(int(k), float(_c0[k]), float(_c1[k])) for k in range(_cnt.shape[0])
                        if (float(_c0[k]) == 0.0) != (float(_c1[k]) == 0.0)]   # 한쪽만 0 (둘 다 0 은 별개)
                if _bad:
                    self._opsd_joint_warned = True
                    _m = " · ".join(f"과제{k}: vague {int(a)} / specific {int(b)}" for k, a, b in _bad)
                    print(f"[opsd-joint] ❌ **전제 위반** — 한 조건의 표본이 0 인 과제가 있다: {_m}\n"
                          f"             joint 자기증류는 두 조건이 같은 배치에 있어야 한다. instruction_type=mixed 인지,\n"
                          f"             롤아웃 인스턴스 배정이 한쪽으로 몰리지 않았는지 확인하라.\n"
                          f"             (무시하려면 OPSD_JOINT_REQUIRE_BOTH=0 — 권장하지 않는다)", flush=True)
                    raise RuntimeError(f"[opsd-joint] 전제 위반: {_m}")
            except RuntimeError:
                raise
            except Exception as _e:
                print(f"[opsd-joint] ⚠ 전제 가드 자체가 실패(학습은 계속): {_e}", flush=True)
            # ══════════════════════════════════════════════════════════════════════
            _valid = _cnt > 0
            _p_new = _suc / _cnt.clamp_min(1.0)
            _p_old = getattr(self, "_opsd_jp", None)
            if not torch.is_tensor(_p_old) or tuple(_p_old.shape) != (_K, 2):
                _p = torch.where(_valid, _p_new, torch.full_like(_p_new, float("nan")))
            else:
                _p_old = _p_old.to(_dev)
                _p = torch.where(_valid, torch.where(torch.isnan(_p_old), _p_new, 0.5 * _p_old + 0.5 * _p_new), _p_old)
            _dir_old = getattr(self, "_opsd_jdir", None)
            if not torch.is_tensor(_dir_old) or _dir_old.numel() != _K:
                _dir_old = torch.ones(_K, dtype=torch.float32, device=_dev)      # 시작 = specific 이 교사
            _dir_old = _dir_old.to(_dev).float()
            _m = 0.0
            _pv = torch.nan_to_num(_p[:, 0], nan=0.0); _ps = torch.nan_to_num(_p[:, 1], nan=0.0)
            _both = (~torch.isnan(_p[:, 0])) & (~torch.isnan(_p[:, 1]))
            _to_v = _both & (_dir_old >= 0.5) & (_pv > _ps + _m)
            _to_s = _both & (_dir_old < 0.5) & (_ps > _pv + _m)
            _dir = torch.where(_to_v, torch.zeros_like(_dir_old), torch.where(_to_s, torch.ones_like(_dir_old), _dir_old))
            _dir = torch.ones_like(_dir_old)         # 교사 고정 = specific (다중 학생: 학생이 여럿이라 우열 규칙을 안 쓴다)
            self._opsd_jp, self._opsd_jdir = _p, _dir
            # 래칫 점수 = 과제별 **교사 조건** 성공률의 평균 (dir_k 가 최고 조건을 가리키므로 방향 전환에 무관)
            try:
                _tside = torch.where(_dir >= 0.5, _p[:, 1], _p[:, 0])
                _ok = ~torch.isnan(_tside)
                if bool(_ok.any()):
                    self._opsd_ratchet_score = float(_tside[_ok].mean())
            except Exception:
                pass
            self._opsd_update_lambda()      # adaptive λ (2026-09-18). 점수가 정해진 **뒤**여야 한다
            self._opsd_update_ppo_lr()      # clip_fraction 목표 PPO lr (2026-09-19). 직전 회차 cf 를 쓴다
            _flip = [self._opsd_task_names[k][:20] for k in range(_K) if float(_dir[k]) != float(_dir_old[k])]
            print("[opsd-joint] " + " | ".join(
                f"{self._opsd_task_names[k][:22]}: v={float(_p[k, 0]):.3f}({int(_suc[k, 0])}/{int(_cnt[k, 0])}) "
                f"s={float(_p[k, 1]):.3f}({int(_suc[k, 1])}/{int(_cnt[k, 1])}) 교사={'specific' if float(_dir[k]) >= 0.5 else 'vague'}"
                for k in range(_K)) + (f" · 방향 전환: {', '.join(_flip)}" if _flip else ""), flush=True)
            # 회차 요약 한 줄 — 감시자(watch_js.sh)가 이 줄을 읽는다. 교사 = it 1(정식 specific 16 env × 과제 4 = 64),
            #   학생 = it 0(학습 10 중 3 문장, 64). 성공은 terminations & +1 보상(위 규약 그대로).
            _ep_js = int(getattr(self, "_opsd_epoch_n", 0) or 0)
            _ts, _tn = float(_suc[:, 1].sum()), float(_cnt[:, 1].sum())
            _ss, _sn = float(_suc[:, 0].sum()), float(_cnt[:, 0].sum())
            print(f"[opsd-js] 회차 {_ep_js} 교사 {int(_ts)}/{int(_tn)} = {100 * _ts / max(1.0, _tn):.1f}% · "
                  f"학생 {int(_ss)}/{int(_sn)} = {100 * _ss / max(1.0, _sn):.1f}% · 과제별 교사 "
                  + " ".join(f"{self._opsd_task_names[k][:10]}={int(_suc[k, 1])}/{int(_cnt[k, 1])}" for k in range(_K))
                  + " · 학생 " + " ".join(f"{int(_suc[k, 0])}/{int(_cnt[k, 0])}" for k in range(_K)), flush=True)
            # 붕괴 감지기 (joint 경로): 교사 성공률은 여기서 준다(t3c 의 교사 슬롯 통계가 없다). OPSDCollapse 는 위에서 재전파된다.
            self._opsd_collapse_check(_ep_js, [], teacher_rate=(_ts / _tn) if _tn > 0 else float("nan"))
        except OPSDCollapse:
            raise                          # ⚠ 위와 같은 이유
        except Exception as _e:
            import traceback as _tb
            print(f"[opsd-joint] ❌ 방향 갱신 실패(이전 방향 유지): {_e}", flush=True); _tb.print_exc()
        try:
            self._opsd_js_write_assign(int(getattr(self, "_opsd_epoch_n", 0) or 0) + 2)
        except Exception as _e:
            import traceback as _tb
            print(f"[opsd-js] ⚠ 다음 회차 배정 쓰기 실패(직전 배정 유지): {_e}", flush=True); _tb.print_exc()

    def _opsd_teacher_tokens(self, tok: torch.Tensor, mask: torch.Tensor, imap=None):
        """student 프롬프트 토큰 → **지시문만 teacher 로 바꾼** 토큰 (state 는 보존).

        imap: 지시문 맵 override (기본 self._opsd_imap). 2026-09-15 바인딩 증폭이 대립쌍 맵으로 한 번 더 부른다.

        pi05 프롬프트는 `Task: {지시문}, State: {이산화 관절};\nAction: ` 이라 샘플마다 state
        가 다르다. 통째로 갈아끼우면 형식까지 바뀌어 로그확률 차이가 지시문이 아니라
        형식 차이를 재게 된다(2026-08-25 초판의 실수). 그래서 **디코드 → 지시문 치환 →
        재인코드** 로 state 를 그대로 둔 채 지시문만 바꾼다. 배치당 수십 회 인코드라
        모델 forward 한 번에 비해 비용은 무시할 수준이다.
        """
        self._opsd_sf_init()
        sp = self._opsd_sp
        _imap = self._opsd_imap if imap is None else imap
        L = tok.shape[1]
        out_t, out_m, hit = [], [], []
        tl = tok.detach().cpu().tolist()
        ml = mask.detach().cpu().to(torch.bool).tolist()
        for row, mrow in zip(tl, ml):
            ids = [int(t) for t, m in zip(row, mrow) if m]
            text = sp.decode(ids)
            new = None
            if text.startswith("Task: ") and ", State: " in text:
                instr = text[6:text.index(", State: ")]
                tgt = _imap.get(instr)
                if tgt is not None:
                    new = "Task: " + tgt + text[text.index(", State: "):]
            if new is None:
                out_t.append(row); out_m.append([bool(x) for x in mrow]); hit.append(False); continue
            nt = sp.encode(new, add_bos=True)
            if len(nt) < L:
                nm = [True] * len(nt) + [False] * (L - len(nt)); nt = nt + [0] * (L - len(nt))
            else:
                nt = nt[:L]; nm = [True] * L
            out_t.append(nt); out_m.append(nm); hit.append(True)
        dev = tok.device
        return (torch.tensor(out_t, dtype=tok.dtype, device=dev),
                torch.tensor(out_m, dtype=mask.dtype, device=dev),
                torch.tensor(hit, dtype=torch.bool, device=dev))

    def _opsd_student_inputs(self, forward_inputs):
        """증류 항의 **학생 프롬프트만** 바꾼 forward_inputs (OPSD_SF_STUDENT_MAP 이 있을 때만).

        맵이 없으면 원본을 그대로 돌려준다 — 기존 팔의 동작은 한 글자도 안 바뀐다.
        PPO surrogate 는 원본 forward_inputs 를 쓰므로 롤아웃 문장(specific)과 일치한다;
        ratio 가 롤아웃과 다른 문장에서 계산되는 일은 없다.
        """
        self._opsd_sf_init()
        _sm = getattr(self, "_opsd_stumap", None)
        if not _sm or "tokenized_prompt" not in forward_inputs:
            return forward_inputs
        _tt, _tm, _hit = self._opsd_teacher_tokens(
            forward_inputs["tokenized_prompt"], forward_inputs["tokenized_prompt_mask"], imap=_sm)
        _fi = dict(forward_inputs)
        _fi["tokenized_prompt"] = _tt
        _fi["tokenized_prompt_mask"] = _tm
        _n = int(getattr(self, "_opsd_stu_n", 0)) + 1
        self._opsd_stu_n = _n
        if _n <= 2 or _n % 100 == 0:
            print(f"[opsd-stu] #{_n} 학생 프롬프트 specific→vague 치환 (적중 {float(_hit.float().mean()):.2f})", flush=True)
        return _fi

    def _build_sft_data_loader(self):
        if SupportedModel(self.cfg.actor.model.model_type) in [SupportedModel.OPENPI]:
            repo_id = resolve_lerobot_repo_id(self.cfg.actor.get("sft_data_path"))
            if repo_id is None:
                raise ValueError(
                    "actor.sft_data_path must be set to a local dataset path or "
                    "LeRobot repo id when enable_sft_co_train=True."
                )

            import openpi.training.data_loader as _data

            from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

            if "config_name" not in self.cfg.actor:
                raise ValueError(
                    "config_name is required when enable_sft_co_train=True"
                )
            training_config_name = self.cfg.actor.config_name
            # actor.sft_batch_size (2026-09-02): 옵티마이저 스텝당 BC 표본 수.
            #   _train_sft_epoch 은 마이크로배치마다 SFT 배치 **1개**만 당겨온다. 기본 32 면
            #   10 iter = 960 스텝 × 32 = 30,720 표본 = phasemix 데이터셋(146,442 프레임)의
            #   0.21 epoch 뿐이다. fmuniform 씨앗은 그보다 한 자수 많은 BC 를 받았다.
            #   손실 형태를 맞춰도 **양**이 모자라면 그 선을 넘을 수 없으므로 노브를 연다.
            _sft_bs = self.cfg.actor.get("sft_batch_size", None)
            data_loader_config = get_openpi_config(
                training_config_name,
                model_path=self.cfg.actor.model.model_path,
                repo_id=repo_id,
                batch_size=int(_sft_bs) if _sft_bs else None,
                data_kwargs=getattr(self.cfg.actor.model, "openpi_data", None),
            )
            self.data_loader = _data.create_data_loader(
                data_loader_config, framework="pytorch", shuffle=True
            )
            self.sft_iterator = iter(self.data_loader)
            self.train_epoch = 0
            self.sft_loss_weight = self.cfg.actor.get("sft_loss_weight", 0.1)
        else:
            raise KeyError(
                f"not support such model type {self.cfg.actor.model.model_type} for SFT right now."
            )

    def _train_sft_epoch(
        self, metrics_data: dict[str, torch.Tensor], loss: torch.Tensor
    ) -> torch.Tensor:
        """
        Train one epoch of SFT.
        """
        metrics_data["ppo_loss"] = loss.clone().detach().item()

        # Get next data batch
        try:
            observation, actions = next(self.sft_iterator)
        except StopIteration:
            self.train_epoch += 1
            self.data_loader.set_epoch(self.train_epoch)
            self.sft_iterator = iter(self.data_loader)
            observation, actions = next(self.sft_iterator)

        sft_loss = self.model(
            data=(observation, actions),
            forward_type=ForwardType.SFT,
            use_action_chunk_loss=True,
        )
        metrics_data["sft_loss"] = sft_loss.detach().item()
        _gf = getattr(self.model, "last_sft_gate_frac", None)
        if _gf is None and hasattr(self.model, "module"):
            _gf = getattr(self.model.module, "last_sft_gate_frac", None)
        if _gf is not None:
            metrics_data["sft_gate_frac"] = _gf
        # 볼록 혼합: SFT 에 w (PPO 는 위에서 이미 (1−w) 를 곱했다)
        total_loss = loss + self.sft_loss_weight * 1.0 * sft_loss
        loss = total_loss

        metrics_data["loss_ratio"] = (
            np.abs(metrics_data["sft_loss"]) / np.abs(metrics_data["ppo_loss"])
            if np.abs(metrics_data["ppo_loss"]) > 0
            else float("inf")
        )
        if metrics_data["loss_ratio"] > 1e5:
            self.logger.warning(
                "SFT/PPO loss imbalance detected: "
                f"ratio={metrics_data['loss_ratio']:.3e}, "
                f"sft_loss={metrics_data['sft_loss']:.6f}, "
                f"ppo_loss={metrics_data['ppo_loss']:.6f}, "
                f"sft_loss_weight={self.sft_loss_weight:.6f}"
            )
        return loss

    @Worker.timer("run_training")
    def run_training(self) -> None:
        """
        Run the training process using the received rollout batch.
        """
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
        if self.is_optimizer_offloaded:
            self.load_optimizer(self.device)

        self.model.train()
        rollout_size = (
            self.rollout_batch["prev_logprobs"].shape[0]
            * self.rollout_batch["prev_logprobs"].shape[1]
        )
        g = torch.Generator()
        g.manual_seed(self.cfg.actor.seed + self._rank)
        shuffle_id = torch.randperm(rollout_size, generator=g)

        with torch.no_grad():
            self.rollout_batch = process_nested_dict_for_train(
                self.rollout_batch, shuffle_id
            )

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        rollout_size = self.rollout_batch["prev_logprobs"].size(0)
        batch_size_per_rank = self.cfg.actor.global_batch_size // self._world_size
        # in-loop OPSD 교사 a_T 캐시 (2026-09-06): 셔플은 회차당 1회이고 update epoch 마다 같은 순서로 micro 가 나오므로
        #   micro 위치별로 a_T 를 저장해 두 번째 update epoch 부터 재사용한다(교사·관측 모두 고정 → 순수 중복 제거).
        self._opsd_aT_cache = {}
        self._opsd_aT_pos = 0
        self._opsd_aT_hits = 0
        self._opsd_gap_cache = {}
        None          # 프롬프트 밴딧이 바꾼 교사 문장을 이 회차부터 (OPSD_SF_RELOAD=1)
        self._opsd_gap_pos = 0
        self._opsd_aT_per_ue = rollout_size // int(self.cfg.actor.micro_batch_size)
        assert rollout_size % batch_size_per_rank == 0, (
            f"{rollout_size} is not divisible by {batch_size_per_rank}"
        )
        metrics = {}
        update_epoch = self.cfg.algorithm.get("update_epoch", 1)
        for _ in range(update_epoch):
            rollout_dataloader_iter = split_dict_to_chunk(
                self.rollout_batch,
                rollout_size // batch_size_per_rank,
            )
            for train_global_batch in rollout_dataloader_iter:
                # split batch into micro_batches
                train_global_batch_size = train_global_batch["prev_logprobs"].shape[0]
                assert (
                    train_global_batch_size
                    == self.cfg.actor.global_batch_size
                    // torch.distributed.get_world_size()
                )
                assert train_global_batch_size % self.cfg.actor.micro_batch_size == 0, (
                    f"{train_global_batch_size=}, {self.cfg.actor.micro_batch_size}"
                )

                train_micro_batch = split_dict_to_chunk(
                    train_global_batch,
                    train_global_batch_size // self.cfg.actor.micro_batch_size,
                )

                # ── 직교 갱신 (OPSD_ORTHO, 2026-09-18 사용자 지시 "PPO 와 OPSD 각각 직교한 부분만 update")
                #   근거: Farajtabar et al., Orthogonal Gradient Descent for Continual Learning (AISTATS 2020).
                #   분석 전문: opsd/docs/2026-09-18_1330_OGD_ORTHO_PPO_OPSD.md
                #
                #   SEQ_UPDATE 와 같은 두 패스를 돌되 **1단계 뒤에 스텝을 밟지 않는다** — g_PPO 를 그대로
                #   들고 있다가 2단계의 g_OPSD 와 파라미터 공간에서 분해·결합하고 **한 번만** 스텝을 밟는다.
                #   두 그래디언트를 **같은 θ 에서** 재야 분해(직교 성분)가 정의된다. 1단계에서 스텝을
                #   밟아 버리면 두 벡터가 서로 다른 점의 것이라 내적에 기하적 의미가 없다.
                #
                #   ⚠ SEQ_UPDATE 와 달리 전역배치당 옵티마이저 스텝이 **1** 이다 — SEQ_UPDATE 팔의
                #     "lr 을 절반으로" 규약을 그대로 들고 오면 총 이동량이 절반이 된다.
                #   ⚠ a_T 는 PPO 스텝 **전** 가중치로 만들어진다. SEQ_UPDATE 의 "갱신 후 목표" 이점은
                #     여기 없다 — 그것과 직교화는 양립하지 않는다(위 이유).
                _ortho = self._ortho_mixer()
                if _ortho is not None:
                    _ga = self.gradient_accumulation
                    self.optimizer.zero_grad()
                    for idx, batch in enumerate(train_micro_batch):
                        self.train_micro_batch(micro_batch=batch, metrics=metrics,
                                               is_last=(idx + 1) == _ga, phase="ppo")
                    _g_ppo = _ortho.capture(self.model)      # ← 스텝 없음. fp32 사본 2.76 GiB (p≈741M)
                    self.optimizer.zero_grad()
                    if getattr(self, "_opsd_skip_sd", False):
                        _st = _ortho.restore_only_ppo(self.model, _g_ppo)
                        for idx in range(len(train_micro_batch)):
                            train_micro_batch[idx] = None
                    else:
                        for idx, batch in enumerate(train_micro_batch):
                            self.train_micro_batch(micro_batch=batch, metrics=metrics,
                                                   is_last=(idx + 1) == _ga, phase="opsd")
                            train_micro_batch[idx] = None
                        _st = _ortho.mix(self.model, _g_ppo, self.optimizer)
                    del _g_ppo
                    _gn, _lr = self.optimizer_step()
                    _st.update({"actor/grad_norm": _gn, "actor/lr": _lr[0]})
                    append_to_dict(metrics, _st)
                    None
                    continue
                self._opsd_seq_step(train_micro_batch, metrics)
                continue
        # put LR scheduler step here
        self.lr_scheduler.step()
        self.optimizer.zero_grad()
        try:      # 관측 전처리 캐시 해제 + 회차 적중 통계 (2026-09-17)
            _m = getattr(self.model, "_fsdp_wrapped_module", self.model)
            _h, _ms = int(getattr(_m, "_opsd_obs_hits", 0)), int(getattr(_m, "_opsd_obs_miss", 0))
            if _h or _ms:
                print(f"[opsd-obs-cache] 회차 전처리 계산 {_ms}회 · 재사용 {_h}회 (재사용률 {_h / max(1, _h + _ms):.2f})", flush=True)
                _m._opsd_obs_hits = 0; _m._opsd_obs_miss = 0
            self.model.opsd_obs_cache_clear()
        except Exception:
            pass
        clear_memory()
        mean_metric_dict = {key: np.mean(value) for key, value in metrics.items()}
        mean_metric_dict = all_reduce_dict(
            mean_metric_dict, op=torch.distributed.ReduceOp.AVG
        )
        # ── 이 회차의 clip_fraction 을 보관한다. **AVG all_reduce 뒤라 랭크 간 동일**하고,
        #   다음 회차 시작 때 _opsd_update_ppo_lr 이 이 값으로 PPO lr 을 조인다(한 회차 지연).
        #   랭크마다 lr 이 갈리면 no_shard FSDP 에서 가중치가 조용히 어긋나므로 동일성이 전제다.
        _cf = mean_metric_dict.get("actor/clip_fraction", None)
        if _cf is not None:
            try:
                self._opsd_cf_last = float(_cf)
            except Exception:
                pass

        return mean_metric_dict

    def train_micro_batch(
        self,
        micro_batch: dict[str, torch.Tensor],
        metrics: dict[str, list[float]],
        *,
        is_last: bool,
        phase: str = "both",
    ) -> None:
        """phase: "both"(기본, 종전 동작 = 합산 손실 1회 backward) · "ppo"(PPO 만) · "opsd"(OPSD 만).
        "ppo"/"opsd" 는 순차 갱신(OPSD_SEQ_UPDATE=1)에서만 쓰인다 — run_training 이 두 번 돌며 각 단계 뒤에 옵티마이저 스텝을 밟는다."""
        micro_batch = put_tensor_device(micro_batch, self.device)
        if phase == "opsd":
            try:
                self.model.opsd_obs_cache_arm()
            except Exception:
                pass
            _bctx = self.before_micro_batch(self.model, is_last_micro_batch=is_last)
            _fi = micro_batch.get("forward_inputs", None)
            # ── BC 를 성공 궤적으로 제한 (OPSD_BC_SUCCESS_ONLY=1, 2026-09-21 00:4x).
            #   왜: BC 목적함수는 "학생 출력 = 교사 출력" 이라 **프롬프트를 무시하는 해**가 자명해다. 실패 궤적에서는
            #   교사 행동도 실패 행동이라 그 자명해를 막을 근거가 없다. 성공 궤적으로 제한하면 BC 가 "잘 된 행동" 다양체
            #   위에서만 걸려 붕괴가 훨씬 덜 매력적이 된다. 저장소가 이미 비싸게 배운 규칙이다
            #   ("실패 rollout 을 학습 데이터에 넣지 마라" — 부호 가중 −15.6%p · AWR −50.0%p).
            #   ⚠ multi-prompt 경로의 hit 마스크는 **과제 일치만** 본다 — 성공은 안 본다. 그래서 여기서 따로 넘긴다.
            self._opsd_bc_succ = None
            return self._opsd_joint_only(_fi, metrics, _bctx)
        try:
            self.model.opsd_obs_cache_arm()
        except Exception:
            pass
        backward_ctx = self.before_micro_batch(self.model, is_last_micro_batch=is_last)
        advantages = micro_batch["advantages"]
        prev_logprobs = micro_batch["prev_logprobs"]
        returns = micro_batch.get("returns", None)
        prev_values = micro_batch.get("prev_values", None)
        loss_mask = micro_batch.get("loss_mask", None)
        loss_mask_sum = micro_batch.get("loss_mask_sum", None)
        forward_inputs = micro_batch.get("forward_inputs", None)
        # ── 성공률 EMA (2026-09-01): SFB 소등 게이트와 gap-critic 게이트가 공유한다.
        #   마이크로배치당 정확히 1회 갱신 (양쪽 블록이 각자 갱신하면 감쇠가 제곱된다).
        if "opsd_success" in micro_batch:
            _pb0 = float(micro_batch["opsd_success"].reshape(
                micro_batch["opsd_success"].shape[0] if micro_batch["opsd_success"].dim()
                else 1, -1).amax(-1).gt(0).float().mean()) if micro_batch["opsd_success"].numel() else 0.0
            # ⚠ 2026-09-02: rank 별 독립 EMA 는 **게이트를 비대칭으로 만든다**.
            #   실측(v10 11:23): rank A p̂=0.199 w_ppo=0 / rank C p̂=0.602 w_ppo=1 →
            #   한 rank 만 순수 PPO 로 전환해 BC 경사가 25% 희석되고 w 가 비결정적이 됐다.
            #   20표본 마이크로배치 × EMA 0.98(반감기 ~34회) 이라 rank 표류가 크다.
            #   → 전역 평균으로 맞춘다 (모든 rank 가 매 마이크로배치마다 동시 호출하므로 안전).
            try:
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    _t = torch.tensor([_pb0], dtype=torch.float32,
                                      device=Worker.torch_platform.current_device())
                    torch.distributed.all_reduce(_t, op=torch.distributed.ReduceOp.AVG)
                    _pb0 = float(_t.item())
            except Exception as _e:
                pass
            self._opsd_p_ema = 0.98 * getattr(self, "_opsd_p_ema", _pb0) + 0.02 * _pb0

        kwargs = {}
        if SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
        ]:
            kwargs["temperature"] = self.cfg.rollout.sampling_params.temperature_train
            kwargs["top_k"] = self.cfg.rollout.sampling_params.top_k
        elif SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.GR00T,
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.ABOT_M0,
        ]:
            kwargs["prev_logprobs"] = prev_logprobs

        # ── night_exp 2: 성공=PPO / 실패=teacher 방향 (OPSD_SF_BETA>0 일 때만)
        _sfb = 0.0
        _sf_stats = None
        if getattr(self, "_opsd_sf_dead", False):
            _sfb = 0.0
        if _sfb > 0 and forward_inputs is not None and "tokenized_prompt" in forward_inputs \
                and "opsd_success" in micro_batch:
          try:
            # ⚠ 모양은 추론하지 말고 **샘플 단위 스칼라로 환원**한 뒤 브로드캐스트한다.
            #   실측(2026-08-26): advantages [B,1](청크 단위 보상) · opsd_success [B,15](보상 모양)
            #   · logprobs [B,15,8]. 셋이 전부 다르다. 두 번 여기서 죽였다.
            _B = advantages.shape[0]
            _tail = [1] * (advantages.dim() - 1)
            _succ = micro_batch["opsd_success"].reshape(_B, -1).amax(-1)      # [B]
            _fail = (_succ <= 0)
            if not getattr(self, "_opsd_sf_entered", False):
                self._opsd_sf_entered = True
                import sys as _sys
                print(f"[opsd-sf] 진입 — adv{tuple(advantages.shape)} "
                      f"succ{tuple(micro_batch['opsd_success'].shape)} "
                      f"lp{tuple(prev_logprobs.shape)} 실패비율 {float(_fail.float().mean()):.2f}",
                      flush=True, file=_sys.stderr)
            if bool(_fail.any()):
                _tt, _tm, _hit = self._opsd_teacher_tokens(
                    forward_inputs["tokenized_prompt"], forward_inputs["tokenized_prompt_mask"])
                _sub = dict(forward_inputs)
                _sub["tokenized_prompt"] = _tt
                _sub["tokenized_prompt_mask"] = _tm
                with torch.no_grad(), self.amp_context:
                    _out_t = self.model(forward_inputs=_sub, compute_logprobs=True,
                                        compute_entropy=False, compute_values=False, use_cache=False)
                # adv_opsd = log π_T(a) − log π_s(a) — 행동 차원은 합, 나머지는 평균해 [B] 로
                _d = (_out_t["logprobs"] - prev_logprobs).detach().to(advantages.dtype)
                _adv_o = _d.reshape(_B, -1).sum(-1) if _d.dim() > 1 else _d              # [B]
                _use = _fail & _hit.reshape(-1)[: _B].to(torch.bool)                      # [B]
                # 표본이 2개 미만이면 std 가 nan 이 되어 advantage 를 통째로 오염시킨다
                if bool(_use.any()) and int(_use.sum()) >= 2:
                    _sel = _adv_o[_use]
                    # posonly(기본): "실패시엔 낮추지 말고 더 좋은 방향으로만 민다"(사용자 사양).
                    # teacher 가 중앙값보다 더 그럴듯하다고 본 행동만 양수, 나머지는 정확히 0.
                    _ref = _sel.median()
                    _adv_o = torch.clamp(_adv_o - _ref, min=0.0) / (_sel.std() + 1e-6)
                    _sf_stats = (float(_use.float().mean()), float(_sel.std()))
                    _useb = _use.view(_B, *_tail).expand_as(advantages)
                    _advb = _adv_o.view(_B, *_tail).expand_as(advantages)
                    advantages = torch.where(_useb, _sfb * _advb, advantages)
                    if not getattr(self, "_opsd_sf_seen", False):
                        self._opsd_sf_seen = True
                        import sys as _sys
                        print(f"[opsd-sf] 활성 — 실패 샘플 {_sf_stats[0]:.1%}, "
                              f"adv_opsd 원시 std {_sf_stats[1]:.3f}, β={_sfb}",
                              flush=True, file=_sys.stderr)
          except Exception:
            # 밤샘 실행에서 여기서 죽으면 팔 전체를 잃는다 — 눈에 띄게 남기고 PPO 로 강등.
            import traceback as _tb
            print("[opsd-sf] ❌ 실패 → 이번 실행은 순수 PPO 로 강등된다 (결과를 그렇게 읽어야 한다)",
                  flush=True)
            _tb.print_exc()
            self._opsd_sf_dead = True

        compute_values = self.cfg.algorithm.adv_type == "gae"

        # ── 결합 BC (2026-09-06, 사용자 지시 "PPO 결과를 학생으로 대신 써라"):
        #   in-loop OPSD 가 켜져 있고 이 micro 에 BC 차례가 오면 교사 a_T 를 먼저 구해 PPO forward 에 넘긴다.
        #   모델은 같은 prefix 뒤에 BC suffix 블록을 덧붙여 한 번에 계산하고 output_dict["bc_loss"] 로 돌려준다
        #   (학생 prefix forward/backward 1회 절약 ≈ 회차당 ~650 s).
        self._opsd_fused_this = False
        if phase != "ppo":
            # OPSD_LAMBDA_TASKW 는 순차 갱신의 2단계(_opsd_joint_only)에서만 표본별 가중을 건다. 결합/합산 경로로 오면
            # 과제별 가중 없이 기준값 λ_mid 가 균일하게 걸린다 — 그건 다른 방법이다. 기동 검사가 SEQ_UPDATE=1 을 강제하므로
            # 여기 오는 일은 없어야 한다. 왔다면 설정이 새로 갈린 것이니 멈춘다.
            raise OPSDConfigError(f"[opsd-tw] 결합 BC 경로(phase={phase!r})에 들어왔다 — OPSD_LAMBDA_TASKW 는 순차 2단계 전용이다")
        self._opsd_w_vec = None
        if phase != "opsd" and forward_inputs is not None \
                and "tokenized_prompt" in forward_inputs:
            try:
                _ws, _wv = (float(x) for x in ['1.0', '0.1'])
                _, _it = self._opsd_joint_itype_ids(
                    forward_inputs["tokenized_prompt"], forward_inputs["tokenized_prompt_mask"])
                # _it: 1 = 교사(옛: specific), 0 = 학생(옛: vague), -1 = 미매칭 → 원본 유지(1.0)
                _cwt = torch.where(_it == 1, _ws, torch.where(_it == 0, _wv, 1.0))
                _cwt = _cwt.to(advantages.dtype).to(advantages.device)
                advantages = advantages * _cwt.view(-1, *([1] * (advantages.dim() - 1)))
                _n = int(getattr(self, "_opsd_condw_n", 0)) + 1
                self._opsd_condw_n = _n
                if _n <= 2:
                    print(f"[opsd-condw] PPO 조건별 가중 [{'spec/vague'}] ×{_ws} / ×{_wv} · 표본 "
                          f"교사 {int((_it == 1).sum())} 학생 {int((_it == 0).sum())} "
                          f"미매칭 {int((_it < 0).sum())} · 교사 유효몫 "
                          f"{_ws * int((_it == 1).sum()) / max(1e-9, _ws * int((_it == 1).sum()) + _wv * int((_it == 0).sum())):.0%}", flush=True)
            except Exception as _e:
                print(f"[opsd-condw] 가중 실패(무가중으로 진행): {_e}", flush=True)

        # ── joint 자기증류: 교사 a_T 를 **PPO forward 전에** 구하고, 학생 프롬프트가 롤아웃과 같은 표본은 결합 forward 에 얹는다
        #   (2026-09-17, 속도만 — 수식·표본별 손실 정의 불변). 나머지는 아래 in-loop 에서 분리 forward.
        self._opsd_joint_pack = None
        _bc_here = (phase != "ppo")      # 순차 갱신의 1단계(PPO)에서는 BC 를 아예 계산하지 않는다
        if _bc_here and forward_inputs is not None \
                and "tokenized_prompt" in forward_inputs and not getattr(self, "_opsd_inloop_dead", False):
            if (getattr(self, "_opsd_il_n", 0) + 1) % 1 == 0:
                try:
                    _jp = self._opsd_joint_prompts(forward_inputs)
                    _aTj = self._opsd_joint_teacher(forward_inputs, _jp)
                    _same = ((_jp["student_tokens"] == forward_inputs["tokenized_prompt"]).all(dim=1)
                             & (_jp["student_masks"].bool() == forward_inputs["tokenized_prompt_mask"].bool()).all(dim=1))
                    _fuseA = (_same & _jp["hit"]) if self._opsd_joint_fuse_ok() else torch.zeros_like(_jp["hit"])
                    if bool(_fuseA.any()):
                        kwargs["opsd_bc_target"] = _aTj          # 결합 forward 의 S2 블록으로 BC 를 함께 계산
                    self._opsd_joint_pack = (_jp, _aTj, _fuseA)
                except Exception as _e:
                    import traceback as _tb
                    print(f"[opsd-joint-il] ⚠ 결합 준비 실패 → 이 micro 는 분리 경로로: {_e}", flush=True); _tb.print_exc()
                    self._opsd_joint_pack = None
                    kwargs.pop("opsd_bc_target", None)
        if _bc_here and forward_inputs is not None and "tokenized_prompt" in forward_inputs \
                and not getattr(self, "_opsd_inloop_dead", False) and self._opsd_fused_bc_ok():
            if (getattr(self, "_opsd_il_n", 0) + 1) % 1 == 0:
                try:
                    _aT0, _ = self._opsd_teacher_aT(forward_inputs)
                    kwargs["opsd_bc_target"] = _aT0
                    self._opsd_last_aT = _aT0            # 격차 게이트용(2026-09-14)
                    self._opsd_fused_this = True
                except Exception as _e:
                    import traceback as _tb
                    print(f"[opsd-il] ❌ 결합 BC 준비 실패 → 분리 경로로: {_e}", flush=True)
                    _tb.print_exc()

        # ── bf16 compute 실배치 검증 (첫 2 micro만). CPU·무작위 입력으로 잰 값(신호 대비 평균 1.3%)을
        #   **실제 배치·학습 가중치·GPU 커널**로 다시 확인한다. 추정으로 두지 않는다. no_grad 2회 → 비용 무시 가능.
        if os.environ.get("OPSD_BF16_COMPUTE", "0") == "1" and int(getattr(self, "_opsd_bf16_vn", 0)) < 2 \
                and forward_inputs is not None and phase != "opsd":
            self._opsd_bf16_vn = int(getattr(self, "_opsd_bf16_vn", 0)) + 1
            try:
                with torch.no_grad():
                    _o_bf = self.model(forward_inputs=forward_inputs, compute_logprobs=True,
                                       compute_entropy=False, compute_values=False)
                    os.environ["OPSD_BF16_COMPUTE"] = "0"
                    _o_32 = self.model(forward_inputs=forward_inputs, compute_logprobs=True,
                                       compute_entropy=False, compute_values=False)
                    os.environ["OPSD_BF16_COMPUTE"] = "1"
                _d = (_o_bf["logprobs"].float() - _o_32["logprobs"].float()).abs()
                _rm = float(torch.exp(_d.mean()) - 1); _rx = float(torch.exp(_d.max()) - 1)
                print(f"[opsd-bf16] #{self._opsd_bf16_vn} 실배치 fp32 대비 logprob 차 평균 {float(_d.mean()):.3e} "
                      f"최대 {float(_d.max()):.3e} → **ratio 오차 평균 {_rm:.4%} 최대 {_rx:.4%}** "
                      f"(실제 신호 |ratio−1| ≈ 0.08 = actor/ratio_abs). CPU 사전측정은 평균 0.098%%였다", flush=True)
                del _o_bf, _o_32, _d
            except Exception as _e:
                os.environ["OPSD_BF16_COMPUTE"] = "1"
                import traceback as _tb
                print(f"[opsd-bf16] ⚠ 검증 생략(학습은 계속): {_e}", flush=True); _tb.print_exc()

        with self.amp_context:
            output_dict = self.model(
                forward_inputs=forward_inputs,
                compute_logprobs=True,
                compute_entropy=self.cfg.algorithm.entropy_bonus > 0,
                compute_values=compute_values,
                use_cache=False,
                **kwargs,
            )

        if SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.GR00T,
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.ABOT_M0,
        ]:
            prev_logprobs = output_dict["prev_logprobs"]

        loss_kwargs = {
            "loss_type": self.cfg.algorithm.loss_type,
            "logprob_type": self.cfg.algorithm.logprob_type,
            "reward_type": self.cfg.algorithm.reward_type,
            "single_action_dim": self.cfg.actor.model.get("action_dim", 7),
            "logprobs": output_dict["logprobs"],
            "values": output_dict.get("values", None),
            "old_logprobs": prev_logprobs,
            "advantages": advantages,
            "returns": returns,
            "prev_values": prev_values,
            "clip_ratio_high": self.cfg.algorithm.clip_ratio_high,
            "clip_ratio_low": self.cfg.algorithm.clip_ratio_low,
            "value_clip": self.cfg.algorithm.get("value_clip", None),
            "huber_delta": self.cfg.algorithm.get("huber_delta", None),
            "loss_mask": loss_mask,
            "loss_mask_sum": loss_mask_sum,
            "max_episode_steps": self.cfg.env.train.max_episode_steps,
            "task_type": self.cfg.runner.task_type,
            "critic_warmup": self.optimizer_steps < self.critic_warmup_steps,
        }
        # critic-only distillation (2026-08-20): 동결 V_T 헤드 예측과 κ(스텝 선형감쇠).
        # value_aux_decay_steps 개 옵티마이저 스텝에 걸쳐 κ0→0. actor 손실 무관.
        _vaux0 = self.cfg.algorithm.get("value_aux_coef", 0.0)
        if _vaux0 and output_dict.get("values_teacher", None) is not None:
            _vdec = self.cfg.algorithm.get("value_aux_decay_steps", 0)
            _k = 1.0 - (self.optimizer_steps / float(_vdec)) if _vdec > 0 else 1.0
            loss_kwargs["values_teacher"] = output_dict["values_teacher"]
            loss_kwargs["value_aux_coef"] = _vaux0 * max(0.0, _k)

        if SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
        ]:
            loss_kwargs["clip_ratio_c"] = self.cfg.algorithm.get("clip_ratio_c", 3.0)
            if self.cfg.algorithm.get("clip_log_ratio_min") is not None:
                loss_kwargs["clip_log_ratio_min"] = (
                    self.cfg.algorithm.clip_log_ratio_min
                )
            if self.cfg.algorithm.get("clip_log_ratio_max") is not None:
                loss_kwargs["clip_log_ratio_max"] = (
                    self.cfg.algorithm.clip_log_ratio_max
                )
        loss, metrics_data = policy_loss(**loss_kwargs)
        if _bc_here and forward_inputs is not None \
                and "tokenized_prompt" in forward_inputs \
                and not getattr(self, "_opsd_inloop_dead", False):
            try:
                self._opsd_il_n = getattr(self, "_opsd_il_n", 0) + 1
                if self._opsd_il_n % 1 == 0:
                    # ── joint 자기증류 (2026-09-17): 교사 = 학생 = self.model. 과제별 방향(_opsd_jdir)으로 두 프롬프트를 배정하고
                    #   교사 쪽은 no_grad(stop-gradient), 학생 쪽만 그래디언트. **w 없음** — PPO 는 위에서 가중 없이 그대로,
                    #   여기는 λ(OPSD_INLOOP)·BC 를 더한다. 미매칭 행(적중 False)은 손실에서 뺀다.
                    #   속도(2026-09-17): 학생 프롬프트 == 롤아웃 프롬프트인 표본은 위 PPO 결합 forward 의 S2 블록에서 이미 계산됐다
                    #   (output_dict["bc_per_sample"]). 나머지만 여기서 분리 forward 한다. 손실 값은 두 경우 모두 "적중 표본 평균" 으로 동일.
                    _pack = getattr(self, "_opsd_joint_pack", None)
                    if _pack is None:          # 준비 단계가 실패했으면 종전 분리 경로로 전부 계산
                        _jp = self._opsd_joint_prompts(forward_inputs)
                        _aT = self._opsd_joint_teacher(forward_inputs, _jp)
                        _fuseA = torch.zeros_like(_jp["hit"])
                    else:
                        _jp, _aT, _fuseA = _pack
                    _hit = _jp["hit"]
                    _perA = output_dict.get("bc_per_sample", None)
                    if _perA is None:
                        _fuseA = torch.zeros_like(_hit)          # 결합 결과가 없으면 전부 분리로
                    _selB = _hit & (~_fuseA)
                    _nA, _nB = int(_fuseA.sum()), int(_selB.sum())
                    _num, _out = None, None
                    if _nA:
                        _num = (_perA * _fuseA.to(_perA.dtype)).sum()
                    if _nB:
                        _B0 = _hit.shape[0]
                        _fi_s = {k: (v[_selB] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == _B0 else v)
                                 for k, v in forward_inputs.items()}
                        _fi_s["tokenized_prompt"] = _jp["student_tokens"][_selB]
                        _fi_s["tokenized_prompt_mask"] = _jp["student_masks"][_selB]
                        _out = self.model(forward_inputs=_fi_s, opsd_student_bc=True, a_T=_aT[_selB])
                        _perB = _out.get("bc_per_sample_sep", None)
                        _sB = _perB.sum() if _perB is not None else _out["bc_loss"] * _nB
                        _num = _sB if _num is None else _num + _sB
                    if _num is None:                              # 적중 표본이 하나도 없다 — BC 항 없음
                        _bc = torch.zeros((), device=loss.device, dtype=loss.dtype)
                    else:
                        _bc = _num / float(max(1, _nA + _nB))
                        loss = loss + 5.5 * _bc
                    self._opsd_last_aT = _aT
                    metrics_data["actor/opsd_inloop_bc"] = float(_bc.detach())
                    metrics_data["actor/opsd_joint_hit"] = float(_hit.float().mean())
                    metrics_data["actor/opsd_joint_fused_frac"] = float(_nA) / float(max(1, _nA + _nB))
                    _jd = getattr(self, "_opsd_jdir", None); _jpm = getattr(self, "_opsd_jp", None)
                    if torch.is_tensor(_jd):
                        for _k in range(int(_jd.numel())):
                            metrics_data[f"actor/opsd_joint_dir_task{_k}"] = float(_jd[_k])
                            if torch.is_tensor(_jpm) and _jpm.shape[0] > _k:
                                metrics_data[f"actor/opsd_joint_pv_task{_k}"] = float(torch.nan_to_num(_jpm[_k, 0], nan=-1.0))
                                metrics_data[f"actor/opsd_joint_ps_task{_k}"] = float(torch.nan_to_num(_jpm[_k, 1], nan=-1.0))
                    if self._opsd_il_n <= 2 or self._opsd_il_n % 40 == 0:
                        _nv = int((_jp["itypes"] == 0).sum()); _ns = int((_jp["itypes"] == 1).sum())
                        _ds = ",".join("s" if float(x) >= 0.5 else "v" for x in _jd) if torch.is_tensor(_jd) else "s(기본)"
                        _src = _out if _out is not None else output_dict
                        print(f"[opsd-joint-il] #{self._opsd_il_n} BC={float(_bc.detach()):.4f} 적중={float(_hit.float().mean()):.2f} "
                              f"표본 vague={_nv} specific={_ns} · 교사방향(과제순)={_ds} "
                              f"· 결합 {_nA}/분리 {_nB} "
                              f"|a_T|={float(_src.get('aT_absmean', float('nan'))):.4f} t̄={float(_src.get('t_mean', float('nan'))):.3f}", flush=True)
                elif self._opsd_il_n % 1 == 0:
                    if getattr(self, "_opsd_fused_this", False) and "bc_loss" in output_dict:
                        _out, _hit = output_dict, self._opsd_last_hit        # 결합 forward 에서 이미 계산됨
                    else:
                        _aT, _hit = self._opsd_teacher_aT(forward_inputs)
                        self._opsd_last_aT = _aT             # 격차 게이트용(2026-09-14)
                        # 교사 a_T 는 **원본(specific)** 에서 뽑고, 학생만 vague 로 되돌린다(맵이 있을 때만).
                        _out = self.model(
                            forward_inputs=self._opsd_student_inputs(forward_inputs),
                            opsd_student_bc=True, a_T=_aT,
                        )
                    _bc = _out["bc_loss"]
                    _wmix = 1.0
                    if getattr(self, "_opsd_w_vec", None) is not None and "bc_per_sample" in _out:
                        _bcs = _out["bc_per_sample"]
                        _wv = self._opsd_w_vec.to(_bcs.dtype)
                        # 진행도 가중 (2026-09-07). φ<OPSD_BC_PHI_MIN 구간은 증류하지 않는다 —
                        # 개입 우위 실측에서 그 구간의 teacher 기여가 4/4 과제 모두 음수(−12.5p)였다.
                        # φ 컷은 opsd_sfb 경로에만 있었고(OPSD_SFB_PHI_MIN) in-loop BC 는 전 구간에
                        # 걸고 있어 그 손해를 그대로 안고 있었다.
                        _phw = self._opsd_phase_weight(micro_batch, _bcs)
                        if _phw is not None:
                            _wv = _wv * _phw.to(_bcs.dtype)
                        loss = loss + 5.5 * (_wv * _bcs).mean()
                        _wmix = float(_wv.mean())
                        self._opsd_accum_task_bc(_bcs.detach(), _phw)
                        self._opsd_accum_task_gap(forward_inputs, getattr(self, "_opsd_last_aT", None))
                    else:
                        loss = loss + 5.5 * _wmix * _bc
                    metrics_data["actor/opsd_inloop_bc"] = float(_bc.detach())
                    if self._opsd_il_n <= 2 or self._opsd_il_n % 40 == 0:
                        print(f"[opsd-il] #{self._opsd_il_n} BC={float(_bc.detach()):.4f} "
                              f"w_opsd={_wmix:.3f} t̄={float(_out['t_mean']):.3f} "
                              f"|a_T|={float(_out['aT_absmean']):.4f} |a_S|={float(_out.get('aS_absmean',0)):.4f} "
                              f"n={_out.get('aS_n',-1)} |a_S0|={float(_out.get('aS0_absmean',0)):.4f} "
                              f"|a_S|all={float(_out.get('aS_all_absmean',0)):.4f} "
                              f"p_ema={float(getattr(self,'_opsd_p_ema',0.0)):.3f} "
                              f"teacher_hit={float(_hit.float().mean()):.2f} "
                              f"fused={int(bool(getattr(self,'_opsd_fused_this',False)))} "
                              f"aT_cache_hits={getattr(self,'_opsd_aT_hits',0)}", flush=True)
            except Exception as _e:
                import traceback as _tb
                print(f"[opsd-il] ❌ 실패 → 이번 실행은 in-loop OPSD 없이 진행: {_e}", flush=True)
                _tb.print_exc()
                self._opsd_inloop_dead = True

        if _sf_stats is not None:
            metrics_data["opsd_sf/fail_frac"] = _sf_stats[0]
            metrics_data["opsd_sf/adv_std_raw"] = _sf_stats[1]
        entropy_loss = torch.tensor(0.0, device=Worker.torch_platform.current_device())
        if self.cfg.algorithm.entropy_bonus > 0 and not loss_kwargs["critic_warmup"]:
            entropy = output_dict["entropy"]
            entropy = reshape_entropy(
                entropy,
                entropy_type=self.cfg.algorithm.entropy_type,
                action_dim=self.cfg.actor.model.get("action_dim", 7),
                batch_size=output_dict["logprobs"].shape[0],
            )
            entropy_loss = masked_mean(entropy, mask=loss_mask)
            loss -= self.cfg.algorithm.entropy_bonus * entropy_loss
        metrics_data["actor/entropy_loss"] = entropy_loss.detach().item()

        # OPSD_SFT_COTRAIN_OFF=1 — 마이크로배치당 SFT 를 끄고 **내부 BC 루프만** 쓴다.
        #   fmuniform 정확 정합용: BC 기여를 900 옵티마이저 스텝으로만 한정한다
        #   (마이크로배치 경로는 스텝 수를 늘리지 않으면서 배치당 기여를 더한다).
        if self.enable_sft_co_train:
            loss = self._train_sft_epoch(metrics_data, loss)

        loss /= self.gradient_accumulation
        with backward_ctx:
            self.grad_scaler.scale(loss).backward()

        metrics_data["actor/total_loss"] = loss.detach().item()
        append_to_dict(metrics, metrics_data)

    def _opsd_joint_only(self, forward_inputs, metrics, backward_ctx) -> None:
        """순차 갱신(OPSD_SEQ_UPDATE=1)의 **2단계** — PPO 스텝이 끝난 뒤 OPSD 만 계산한다 (2026-09-17 사용자 제안).

        핵심은 **a_T 를 여기서 새로 만든다**는 것이다. 1단계에서 PPO 가 이미 가중치를 올려 놓았으므로 목표가
        "방금 올라간 정책" 이 된다 → 천장을 먼저 올리고 바닥을 끌어올리는 순서가 된다.
        합산 손실(L_PPO + λ·L_BC) 한 번 backward 와 다른 점 둘:
          · 목표가 갱신 전 정책이 아니라 갱신 후 정책이다.
          · Adam 이 두 목적을 **따로** 정규화한다. 합산하면 어떤 파라미터에서 BC 그래디언트가 크면 그 자리의 PPO 기여가
            √v 로 나뉘며 사실상 지워진다(저장소 기록: "Adam 은 손실 스케일에 불변 — lr 에 곱해야 억제된다",
            hard5_opsd_epoch_convexw_chain.sh:154). 순차면 각 스텝의 방향이 한 목적으로만 정해진다.
        ⚠ 여기서는 결합(fusion)을 못 쓴다 — PPO forward 가 없으니 얹을 곳이 없다. 학생 forward 는 전 표본에 대해 돈다.
        """
        if forward_inputs is None or "tokenized_prompt" not in forward_inputs \
                or getattr(self, "_opsd_inloop_dead", False):
            return
        self._opsd_il_n = getattr(self, "_opsd_il_n", 0) + 1
        if self._opsd_il_n % 1 != 0:
            return
        try:
            _jp = self._opsd_joint_prompts(forward_inputs)
            # ← PPO 스텝 **뒤**의 가중치로 목표를 만든다(순차 갱신의 요점). 래칫이면 교사가 스냅샷이라 이 순서의 이득은 없고
            #   남는 것은 Adam 분리뿐이다 — 그래도 해롭지 않으므로 그대로 둔다.
            _aT = self._opsd_joint_teacher(forward_inputs, _jp)
            _fi_s = dict(forward_inputs)
            _fi_s["tokenized_prompt"] = _jp["student_tokens"]; _fi_s["tokenized_prompt_mask"] = _jp["student_masks"]
            _kw_ls = {}
            if (self._opsd_il_n % 20 == 0):
                _kw_ls = {"teacher_lang_tokens": _jp["teacher_tokens"], "teacher_lang_masks": _jp["teacher_masks"]}
            _out = self.model(forward_inputs=_fi_s, opsd_student_bc=True, a_T=_aT, **_kw_ls)
            if "lang_sens" in _out:
                self._opsd_lang_sens_buf = getattr(self, "_opsd_lang_sens_buf", []) + [float(_out["lang_sens"])]
            _hit = _jp["hit"]
            _per = _out.get("bc_per_sample_sep", None)
            _twf = None
            # 과제별 손실 가중 (OPSD_LAMBDA_TASKW): 표본 i 에 λ_{k_i}/λ_mid, _il_w = λ_mid → 손실 = Σ λ_{k_i}·per_i / N_hit.
            #   Adam 분리 아래서 균일한 배율은 무력하다 — 뜻이 있는 것은 과제 간 **비율**과 **정확한 0** 이다.
            #   전 과제 0 이면 _opsd_seq_step 이 이 패스를 아예 건너뛴다(_opsd_skip_sd).
            if _per is None:
                raise OPSDConfigError("[opsd-tw] 모델이 bc_per_sample_sep 를 돌려주지 않는다 — 과제별 가중을 걸 수 없다")
            _hm = _hit.to(_per.dtype)
            _w = self._opsd_tw_weights(_jp["tids"]).to(_per.dtype)
            _bc = (_per * _hm * _w).sum() / _hm.sum().clamp_min(1.0)
            _twf = float(((_w > 0) & _hit).float().sum() / _hit.float().sum().clamp_min(1.0))
            loss = 5.5 * _bc / self.gradient_accumulation
            with backward_ctx:
                self.grad_scaler.scale(loss).backward()
            self._opsd_last_aT = _aT
            append_to_dict(metrics, {"actor/opsd_inloop_bc": float(_bc.detach()),
                                     "actor/opsd_joint_hit": float(_hit.float().mean())})
            if _twf is not None:
                append_to_dict(metrics, {"actor/opsd_tw_active_frac": _twf})
            if self._opsd_il_n <= 2 or self._opsd_il_n % 40 == 0:
                _jd = getattr(self, "_opsd_jdir", None)
                _ds = ",".join("s" if float(x) >= 0.5 else "v" for x in _jd) if torch.is_tensor(_jd) else "s(기본)"
                print(f"[opsd-seq2] #{self._opsd_il_n} BC={float(_bc.detach()):.4f} 적중={float(_hit.float().mean()):.2f} "
                      f"· 교사방향={_ds} · a_T 는 **PPO 스텝 뒤** 가중치로 재계산 "
                      f"|a_T|={float(_out['aT_absmean']):.4f}", flush=True)
        except OPSDConfigError:
            raise                          # 설정 위반은 경고로 강등하지 않는다 — 조용히 OPSD 없이 이어지면 다른 방법이 된다
        except Exception as _e:
            import traceback as _tb
            print(f"[opsd-seq2] ❌ 실패 → 이번 실행은 OPSD 없이 진행: {_e}", flush=True); _tb.print_exc()
            self._opsd_inloop_dead = True

    def set_global_step(self, global_step: int) -> None:
        """
        Set the global step for the model, if needed.
        """
        self.version = global_step
        if hasattr(self.model, "set_global_step"):
            self.model.set_global_step(global_step)

    def finish_global_batch(self, metrics: dict[str, list[float]]) -> None:
        self.torch_platform.empty_cache()
        grad_norm, lr_list = self.optimizer_step()
        self.optimizer.zero_grad()
        metric_data = {
            "actor/grad_norm": grad_norm,
            "actor/lr": lr_list[0],
        }
        if len(lr_list) > 1:
            metric_data["critic/lr"] = lr_list[1]
        append_to_dict(metrics, metric_data)
        None
