#!/usr/bin/env python3
"""
RandOpt simplified. Fully parallelized.
supports multiple datasets and models.
supports resume from previous run.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import gc
import json
import os
import random
from typing import Dict, List

import numpy as np
import ray
import torch
from transformers import AutoTokenizer
from vllm import SamplingParams

from data_handlers import get_dataset_handler, list_datasets
from core import launch_engines, cleanup_engines
from utils.noise_utils import noise_config_key, normalize_noise_spec


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "t", "yes", "y"}:
        return True
    if value in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected true/false, got {value!r}")


def parse_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def candidate_noise_spec(candidate: Dict) -> Dict:
    return {
        "noise_shape": candidate.get("noise_shape", "dense"),
        "noise_rank": candidate.get("noise_rank"),
        "noise_target": candidate.get("noise_target", "all"),
        "noise_seed_policy": candidate.get("noise_seed_policy", "legacy"),
    }


def candidate_key(candidate: Dict) -> tuple:
    return (
        int(candidate["seed"]),
        float(candidate["sigma"]),
        candidate.get("noise_shape", "dense"),
        candidate.get("noise_rank"),
        candidate.get("noise_target", "all"),
        candidate.get("noise_seed_policy", "legacy"),
    )


def candidate_config_key(candidate: Dict) -> str:
    return noise_config_key(candidate_noise_spec(candidate))


def unique_noise_specs(candidates: List[Dict]) -> List[Dict]:
    specs = []
    seen = set()
    for candidate in candidates:
        spec = candidate_noise_spec(candidate)
        key = noise_config_key(spec)
        if key not in seen:
            seen.add(key)
            specs.append(spec)
    return specs


def candidate_train_reward(candidate: Dict, default: float = float("-inf")) -> float:
    value = candidate.get("train_reward")
    return default if value is None else float(value)


def candidate_from_saved_model(model_info: Dict) -> Dict:
    spec = normalize_noise_spec(model_info, default_target="all").to_dict()
    return {
        "seed": int(model_info["seed"]),
        "sigma": float(model_info["sigma"]),
        "noise_shape": spec["noise_shape"],
        "noise_rank": spec["noise_rank"],
        "noise_target": spec["noise_target"],
        "noise_seed_policy": spec["noise_seed_policy"],
        "train_reward": model_info.get("train_reward"),
        "test_accuracy": model_info.get("test_accuracy"),
    }


def saved_model_from_candidate(candidate: Dict, rank: int) -> Dict:
    return {
        "rank": int(rank),
        "seed": int(candidate["seed"]),
        "sigma": float(candidate["sigma"]),
        "noise_shape": candidate.get("noise_shape", "dense"),
        "noise_rank": candidate.get("noise_rank"),
        "noise_target": candidate.get("noise_target", "all"),
        "noise_seed_policy": candidate.get("noise_seed_policy", "legacy"),
        "train_reward": None if candidate.get("train_reward") is None else float(candidate["train_reward"]),
        "test_accuracy": None if candidate.get("test_accuracy") is None else float(candidate["test_accuracy"]),
    }


def format_candidate(candidate: Dict) -> str:
    rank = candidate.get("noise_rank")
    rank_str = "" if rank is None else f", r={rank}"
    reward = candidate.get("train_reward")
    reward_str = "n/a" if reward is None else f"{float(reward):.4f}"
    return (
        f"seed={int(candidate['seed'])}, sigma={float(candidate['sigma'])}"
        f", noise={candidate.get('noise_shape', 'dense')}{rank_str}"
        f", target={candidate.get('noise_target', 'all')}"
        f", seed_policy={candidate.get('noise_seed_policy', 'legacy')}: {reward_str}"
    )


def build_noise_specs(args) -> List[Dict]:
    specs = []
    for shape in args.noise_shape_list:
        if shape == "dense":
            spec = {
                "noise_shape": "dense",
                "noise_rank": None,
                "noise_target": args.noise_target,
                "noise_seed_policy": args.noise_seed_policy,
            }
            specs.append(normalize_noise_spec(spec).to_dict())
        elif shape == "low_rank":
            if not args.noise_rank_list:
                raise ValueError("low_rank noise requires --noise_ranks")
            for rank in args.noise_rank_list:
                spec = {
                    "noise_shape": "low_rank",
                    "noise_rank": int(rank),
                    "noise_target": args.noise_target,
                    "noise_seed_policy": args.noise_seed_policy,
                }
                specs.append(normalize_noise_spec(spec).to_dict())
        else:
            raise ValueError(f"Unknown noise shape {shape!r}; expected dense or low_rank")
    if not specs:
        raise ValueError("At least one noise shape must be provided")
    return specs


def build_balanced_candidates(args) -> List[Dict]:
    rng = np.random.default_rng(seed=args.global_seed)
    configs = []
    for sigma in args.sigma_list:
        for spec in args.noise_specs:
            configs.append({"sigma": float(sigma), **spec})

    all_seeds = rng.choice(2**31, size=args.population_size, replace=False).tolist()
    candidates = []
    seed_idx = 0
    while len(candidates) < args.population_size:
        cycle = list(configs)
        rng.shuffle(cycle)
        for config in cycle:
            if len(candidates) >= args.population_size:
                break
            candidates.append({"seed": int(all_seeds[seed_idx]), **config})
            seed_idx += 1
    return candidates


def parse_args():
    parser = argparse.ArgumentParser(
        description="RandOpt",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--dataset", type=str, default="gsm8k", choices=list_datasets(),
                        help="Dataset to use")
    parser.add_argument("--train_data_path", type=str, default=None,
                        help="Override default train data path")
    parser.add_argument("--test_data_path", type=str, default=None,
                        help="Override default test data path")
    parser.add_argument("--train_samples", type=int, default=200,
                        help="Number of train samples for perturbation selection")
    parser.add_argument("--test_samples", type=int, default=None,
                        help="Max test samples (None = all)")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--precision", type=str, choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--max_tokens", type=int, default=None,
                        help="Override default max_tokens for dataset")
    parser.add_argument("--sigma_values", type=str, default="0.0001,0.0005,0.001,0.002,0.005,0.01",
                        help="Comma-separated sigma values")
    parser.add_argument("--noise_shapes", type=str, default="dense",
                        help="Comma-separated noise shapes to sample: dense,low_rank")
    parser.add_argument("--noise_ranks", type=str, default="4,8,16",
                        help="Comma-separated ranks used by low_rank noise")
    parser.add_argument("--noise_seed_policy", type=str, choices=["legacy", "paramwise"], default="legacy",
                        help="Seed policy for generated noise")
    parser.add_argument("--noise_target", type=str, choices=["all", "2d"], default="all",
                        help="Parameter target for perturbations")
    parser.add_argument("--population_size", type=int, default=30,
                        help="Total number of perturbations to evaluate")
    parser.add_argument("--top_k_ratios", type=str, default="0.01,0.05,0.1",
                        help="Comma-separated ratios of population_size (e.g., '0.01,0.05,0.1' for 1%%,5%%,10%%)")
    parser.add_argument("--eval_ensemble", type=str2bool, default=True,
                        help="Whether to run top-k majority-vote ensemble evaluation")
    parser.add_argument("--eval_top_single", type=int, default=0,
                        help="Evaluate top-N single perturbations per noise config on the test set (0 disables)")
    parser.add_argument("--num_engines", type=int, default=4,
                        help="Number of vLLM engines (typically = num GPUs / tp)")
    parser.add_argument("--tp", type=int, default=1,
                        help="Tensor parallel size per engine (use 2+ for 7B+ models)")
    parser.add_argument("--cuda_devices", type=str, default="0,1,2,3")
    parser.add_argument("--global_seed", type=int, default=42)
    parser.add_argument("--experiment_dir", type=str, default="es-experiment")
    parser.add_argument("--resume_dir", type=str, default=None,
                        help="Resume from a previous run directory (skips sampling, goes directly to ensemble eval)")
    
    args = parser.parse_args()
    
    args.sigma_list = [float(s) for s in parse_csv(args.sigma_values)]
    args.noise_shape_list = parse_csv(args.noise_shapes)
    args.noise_rank_list = [int(r) for r in parse_csv(args.noise_ranks)]
    args.noise_specs = build_noise_specs(args)
    ratios = [float(r) for r in parse_csv(args.top_k_ratios)]
    args.top_k_list = sorted(set(max(1, int(r * args.population_size)) for r in ratios), reverse=True)
    args.max_top_k = args.top_k_list[0]
    
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_devices
    random.seed(args.global_seed)
    np.random.seed(args.global_seed)
    torch.manual_seed(args.global_seed)
    torch.cuda.manual_seed_all(args.global_seed)
    
    return args


def load_data(handler, args):
    """Load train and test data."""
    train_path = args.train_data_path or handler.default_train_path
    test_path = args.test_data_path or handler.default_test_path
    
    print(f"Loading {handler.name} data...")
    if train_path == test_path:
        # Same file - split by index (e.g., MATH500)
        all_data = handler.load_data(train_path, split="train", max_samples=None)
        train_datas = all_data[:args.train_samples]
        test_datas = all_data[args.train_samples:] if args.test_samples is None else all_data[args.train_samples:args.train_samples + args.test_samples]
        if len(test_datas) < 50:
            print(f"  Warning: Only {len(test_datas)} test samples. Using all for both.")
            test_datas = all_data
    else:
        train_datas = handler.load_data(train_path, split="train", max_samples=args.train_samples)
        test_datas = handler.load_data(test_path, split="test", max_samples=args.test_samples)
    
    print(f"  Train: {len(train_datas)} | Test: {len(test_datas)}")
    return train_datas, test_datas


def evaluate_base_model(engines, handler, train_prompts, test_prompts, train_datas, test_datas, sampling_params):
    """Evaluate base model on train and test sets."""
    print(f"\n{'='*60}\nBASE MODEL EVALUATION\n{'='*60}")
    
    train_outputs = ray.get(engines[0].generate.remote(train_prompts, sampling_params, use_tqdm=False))
    base_train = handler.postprocess_outputs(train_outputs, train_datas)
    print(f"Train: {base_train*100:.2f}%")
    
    test_outputs = ray.get(engines[0].generate.remote(test_prompts, sampling_params, use_tqdm=False))
    base_test = handler.postprocess_outputs(test_outputs, test_datas)
    print(f"Test:  {base_test*100:.2f}%")
    
    return base_train, base_test


def run_sampling(args, engines, handler, train_prompts, train_datas, sampling_params):
    """Run perturbation sampling."""
    print(f"\n{'='*60}\nPERTURBATION SAMPLING\n{'='*60}")
    print(f"Budget: {args.population_size} | Sigmas: {args.sigma_list}")
    print(f"Noise configs: {[noise_config_key(spec) for spec in args.noise_specs]}")

    candidates = build_balanced_candidates(args)
    results: List[Dict] = []
    candidate_idx = 0
    num_engines = len(engines)

    samples_evaluated, batch_idx = 0, 0

    while samples_evaluated < args.population_size:
        batch_size = min(num_engines, args.population_size - samples_evaluated)
        batch = candidates[candidate_idx:candidate_idx + batch_size]
        candidate_idx += batch_size

        # Evaluate batch
        ray.get([
            engines[i].collective_rpc.remote(
                "perturb_self_weights",
                args=(int(candidate["seed"]), float(candidate["sigma"]), False, candidate_noise_spec(candidate)),
            )
            for i, candidate in enumerate(batch)
        ])

        outputs = ray.get([engines[i].generate.remote(train_prompts, sampling_params, use_tqdm=False)
                          for i in range(len(batch))])

        ray.get([
            engines[i].collective_rpc.remote(
                "restore_self_weights",
                args=(int(candidate["seed"]), float(candidate["sigma"]), False, candidate_noise_spec(candidate)),
            )
            for i, candidate in enumerate(batch)
        ])

        # Process results
        rewards = []
        for i, candidate in enumerate(batch):
            r = handler.postprocess_outputs(outputs[i], train_datas)
            result = dict(candidate)
            result["train_reward"] = float(r)
            results.append(result)
            rewards.append(r)

        samples_evaluated += len(batch)
        batch_idx += 1
        print(f"  Batch {batch_idx} | {samples_evaluated}/{args.population_size} | {['%.3f' % r for r in rewards]}")
    
    print(f"\nSampling done.")
    
    # Summary
    print(f"\n{'='*60}\nSAMPLING COMPLETE\n{'='*60}")
    
    # Calculate sigma stats
    sigma_rewards: Dict[float, List[float]] = {s: [] for s in args.sigma_list}
    for result in results:
        sigma_rewards[float(result["sigma"])].append(float(result["train_reward"]))

    for sigma in args.sigma_list:
        rewards_list = sigma_rewards[sigma]
        if rewards_list:
            print(f"  σ={sigma}: mean={np.mean(rewards_list):.4f}, n={len(rewards_list)}")

    config_rewards = defaultdict(list)
    for result in results:
        config_rewards[candidate_config_key(result)].append(float(result["train_reward"]))
    for key in sorted(config_rewards):
        rewards_list = config_rewards[key]
        print(f"  {key}: mean={np.mean(rewards_list):.4f}, n={len(rewards_list)}")

    # Find best sigma
    best_sigma = max(args.sigma_list, key=lambda s: np.mean(sigma_rewards[s]) if sigma_rewards[s] else 0)
    print(f"\n★ Best sigma: {best_sigma}")

    return results, best_sigma


def run_ensemble_evaluation(args, engines, handler, test_prompts, test_datas, top_k_perturbs, sampling_params, base_test):
    """Run ensemble evaluation with majority voting. Memory-efficient version."""
    max_k = min(args.max_top_k, len(top_k_perturbs))
    num_samples = len(test_datas)
    num_engines = len(engines)
    print(f"\n{'='*60}\nENSEMBLE EVALUATION\n{'='*60}")
    eval_k_values = [k for k in args.top_k_list if k <= max_k]
    print(f"K values: {eval_k_values} | Test samples: {num_samples}")
    
    # Memory-efficient: only store extracted answers (strings), not full text
    # all_answers[model_idx][sample_idx] = answer_string (or "" if invalid)
    all_answers = [None] * max_k
    
    total_batches = (max_k + num_engines - 1) // num_engines

    for batch_idx in range(total_batches):
        start, end = batch_idx * num_engines, min((batch_idx + 1) * num_engines, max_k)
        batch_perturbs = top_k_perturbs[start:end]

        if batch_idx % 10 == 0 or batch_idx == total_batches - 1:
            print(f"  Batch {batch_idx + 1}/{total_batches} ({len(batch_perturbs)} models)...", flush=True)

        ray.get([
            engines[i].collective_rpc.remote(
                "perturb_self_weights",
                args=(int(candidate["seed"]), float(candidate["sigma"]), False, candidate_noise_spec(candidate)),
            )
            for i, candidate in enumerate(batch_perturbs)
        ])

        batch_outputs = ray.get([engines[i].generate.remote(test_prompts, sampling_params, use_tqdm=False)
                                 for i in range(len(batch_perturbs))])

        ray.get([
            engines[i].collective_rpc.remote(
                "restore_self_weights",
                args=(int(candidate["seed"]), float(candidate["sigma"]), False, candidate_noise_spec(candidate)),
            )
            for i, candidate in enumerate(batch_perturbs)
        ])
        
        # Extract answers immediately and discard outputs to save memory
        for local_idx, global_idx in enumerate(range(start, end)):
            outputs = batch_outputs[local_idx]
            answers_for_model = []
            for i in range(num_samples):
                response_text = outputs[i].outputs[0].text
                # For countdown: extract_answer_for_voting returns (answer, is_valid, reject_info)
                if handler.name == "countdown":
                    numbers = test_datas[i].get("numbers")
                    answer, is_valid, _ = handler.extract_answer_for_voting(response_text, numbers=numbers)
                    answers_for_model.append(answer if is_valid else "")
                elif hasattr(handler, 'extract_answer_for_voting'):
                    answer = handler.extract_answer_for_voting(response_text)
                    answers_for_model.append(answer or "")
                else:
                    answer = handler.extract_answer(response_text)
                    answers_for_model.append(answer or "")
            all_answers[global_idx] = answers_for_model
        
        # Immediately free batch outputs
        del batch_outputs
        gc.collect()
    
    print(f"\nGeneration completed.")
    
    # Evaluate for each K value (majority voting)
    print(f"\nMajority voting...")
    ensemble_results = {}
    
    for k_value in eval_k_values:
        correct = 0
        
        for idx, data in enumerate(test_datas):
            # Collect answers from top-k models (only non-empty)
            answers = [all_answers[m][idx] for m in range(k_value) if all_answers[m][idx]]
            
            if answers:
                counter = Counter(answers)
                final = counter.most_common(1)[0][0]
                if hasattr(handler, 'is_voted_answer_correct'):
                    is_correct = handler.is_voted_answer_correct(final, data["ground_truth"])
                else:
                    formatted = handler.format_answer_for_check(final)
                    is_correct = handler.is_answer_correct(formatted, data["ground_truth"])
                if is_correct:
                    correct += 1
        
        acc = correct / num_samples * 100
        ensemble_results[k_value] = {"accuracy": acc, "correct": correct}
        print(f"  K={k_value}: {acc:.2f}% ({correct}/{num_samples}) [+{acc - base_test*100:.2f}%]")
    
    # Clean up all_answers after evaluation
    del all_answers
    gc.collect()
    
    return ensemble_results


def select_single_model_candidates(sorted_candidates: List[Dict], top_n: int):
    """Select top-N overall and top-N per noise config without duplicates."""
    if top_n <= 0:
        return []

    selected = {}
    sources = defaultdict(list)

    def add(candidate, source):
        key = candidate_key(candidate)
        selected.setdefault(key, candidate)
        sources[key].append(source)

    for candidate in sorted_candidates[:top_n]:
        add(candidate, "overall")

    by_config = defaultdict(list)
    for candidate in sorted_candidates:
        by_config[candidate_config_key(candidate)].append(candidate)
    for config_key, candidates in by_config.items():
        for candidate in candidates[:top_n]:
            add(candidate, config_key)

    ordered = sorted(
        selected.values(),
        key=candidate_train_reward,
        reverse=True,
    )
    return [(candidate, sources[candidate_key(candidate)]) for candidate in ordered]


def run_single_model_evaluation(args, engines, handler, test_prompts, test_datas, sorted_candidates, sampling_params, base_test):
    """Evaluate top single perturbations on the test set."""
    selected = select_single_model_candidates(sorted_candidates, args.eval_top_single)
    if not selected:
        return {}

    num_engines = len(engines)
    total_batches = (len(selected) + num_engines - 1) // num_engines
    print(f"\n{'='*60}\nSINGLE MODEL EVALUATION\n{'='*60}")
    print(f"Evaluating {len(selected)} unique perturbations (top {args.eval_top_single} overall/per config)")

    model_results = []
    for batch_idx in range(total_batches):
        start, end = batch_idx * num_engines, min((batch_idx + 1) * num_engines, len(selected))
        batch = selected[start:end]
        batch_candidates = [item[0] for item in batch]

        print(f"  Batch {batch_idx + 1}/{total_batches} ({len(batch_candidates)} models)...", flush=True)
        ray.get([
            engines[i].collective_rpc.remote(
                "perturb_self_weights",
                args=(int(candidate["seed"]), float(candidate["sigma"]), False, candidate_noise_spec(candidate)),
            )
            for i, candidate in enumerate(batch_candidates)
        ])

        batch_outputs = ray.get([
            engines[i].generate.remote(test_prompts, sampling_params, use_tqdm=False)
            for i in range(len(batch_candidates))
        ])

        ray.get([
            engines[i].collective_rpc.remote(
                "restore_self_weights",
                args=(int(candidate["seed"]), float(candidate["sigma"]), False, candidate_noise_spec(candidate)),
            )
            for i, candidate in enumerate(batch_candidates)
        ])

        for local_idx, (candidate, sources) in enumerate(batch):
            score = float(handler.postprocess_outputs(batch_outputs[local_idx], test_datas))
            candidate["test_accuracy"] = score
            result = saved_model_from_candidate(candidate, rank=0)
            result.pop("rank", None)
            result["noise_config"] = candidate_config_key(candidate)
            result["selection_sources"] = sources
            result["test_delta_vs_base"] = score - float(base_test)
            model_results.append(result)

        del batch_outputs
        gc.collect()

    by_config = {}
    for key in sorted({item["noise_config"] for item in model_results}):
        items = [item for item in model_results if item["noise_config"] == key]
        best = max(items, key=lambda item: item["test_accuracy"])
        by_config[key] = {
            "evaluated": len(items),
            "best_test_accuracy": float(best["test_accuracy"]),
            "best_train_reward": float(best["train_reward"]) if best["train_reward"] is not None else None,
            "best_seed": int(best["seed"]),
            "best_sigma": float(best["sigma"]),
            "best_noise_rank": best.get("noise_rank"),
        }

    best_model = max(model_results, key=lambda item: item["test_accuracy"])
    print("\nSingle-model test results:")
    for key, stats in by_config.items():
        print(
            f"  {key}: best={stats['best_test_accuracy']*100:.2f}% "
            f"[+{(stats['best_test_accuracy'] - base_test)*100:.2f}%], "
            f"n={stats['evaluated']}"
        )
    print(
        f"  Best overall: {best_model['test_accuracy']*100:.2f}% "
        f"[+{best_model['test_delta_vs_base']*100:.2f}%] | "
        f"{best_model['noise_config']} | seed={best_model['seed']}"
    )

    return {
        "eval_top_single": int(args.eval_top_single),
        "evaluated_count": len(model_results),
        "base_test_accuracy": float(base_test),
        "models": model_results,
        "by_noise_config": by_config,
        "best_model": best_model,
    }


def summarize_sampling_results(args, sampling_results: List[Dict]):
    sigma_rewards: Dict[float, List[float]] = {s: [] for s in args.sigma_list}
    for result in sampling_results:
        if result.get("train_reward") is not None:
            sigma_rewards.setdefault(float(result["sigma"]), []).append(float(result["train_reward"]))
    sigma_stats = {
        str(s): {
            "mean": float(np.mean(sigma_rewards[s])) if sigma_rewards[s] else 0.0,
            "count": len(sigma_rewards[s]),
        }
        for s in sigma_rewards
    }

    grouped = defaultdict(list)
    for result in sampling_results:
        if result.get("train_reward") is not None:
            grouped[candidate_config_key(result)].append(result)
    noise_config_stats = {}
    for key, items in grouped.items():
        best = max(items, key=candidate_train_reward)
        rewards = [float(item["train_reward"]) for item in items]
        noise_config_stats[key] = {
            "mean": float(np.mean(rewards)) if rewards else 0.0,
            "count": len(items),
            "best_train_reward": float(best["train_reward"]),
            "best_seed": int(best["seed"]),
            "best_sigma": float(best["sigma"]),
            "best_noise_shape": best.get("noise_shape", "dense"),
            "best_noise_rank": best.get("noise_rank"),
        }

    return sigma_stats, noise_config_stats


def save_results(args, logging_dir, model_saves_dir, base_model_path, handler,
                 base_train, base_test, top_k_perturbs, top_k_rewards,
                 ensemble_results, sampling_results, best_sigma, single_model_results):
    print(f"\n=== Saving Results ===")
    
    seeds_info = {
        "base_model_path": base_model_path,
        "best_sigma": best_sigma,
        "noise_specs": unique_noise_specs(top_k_perturbs),
        "top_k_models": [
            saved_model_from_candidate(candidate, i + 1)
            for i, candidate in enumerate(top_k_perturbs)
        ],
    }
    with open(f"{model_saves_dir}/top_k_seeds.json", "w") as f:
        json.dump(seeds_info, f, indent=4)

    sigma_stats, noise_config_stats = summarize_sampling_results(args, sampling_results)

    # Save full results
    results = {
        "dataset": args.dataset,
        "model": args.model_name,
        "train_samples": args.train_samples,
        "test_samples": args.test_samples,
        "base_train_accuracy": base_train,
        "base_test_accuracy": base_test,
        "noise_specs": args.noise_specs,
        "sigma_stats": sigma_stats,
        "noise_config_stats": noise_config_stats,
        "best_sigma": best_sigma,
        "ensemble_results": {str(k): v for k, v in ensemble_results.items()},
        "single_model_results": single_model_results,
        "top_k_perturbs": [(int(candidate["seed"]), float(candidate["sigma"])) for candidate in top_k_perturbs],
        "top_k_perturb_records": [
            saved_model_from_candidate(candidate, i + 1)
            for i, candidate in enumerate(top_k_perturbs)
        ],
        "top_k_train_rewards": [float(r) for r in top_k_rewards],
    }
    
    with open(f"{logging_dir}/results.json", "w") as f:
        json.dump(results, f, indent=4)
    
    print(f"Results saved to {logging_dir}/")


def main(args):
    handler = get_dataset_handler(args.dataset)
    max_tokens = args.max_tokens or handler.default_max_tokens
    
    is_resume = args.resume_dir is not None
    
    print(f"{'='*60}")
    print(f"ES Ensemble - {handler.name.upper()} {'[RESUME]' if is_resume else ''}")
    print(f"{'='*60}")
    print(f"Model: {args.model_name}")
    print(f"Population: {args.population_size} | Top-K: {args.top_k_list} | Engines: {args.num_engines} | TP: {args.tp}")
    print(f"Noise configs: {[noise_config_key(spec) for spec in args.noise_specs]}")
    print(f"Eval ensemble: {args.eval_ensemble} | Eval top single: {args.eval_top_single}")
    
    # Ray setup
    if os.environ.get("RAY_ADDRESS"):
        ray.init(address="auto", ignore_reinit_error=True)
    else:
        ray.init(address="local", ignore_reinit_error=True)
    
    if is_resume:
        # Resume mode: load saved seeds
        with open(f"{args.resume_dir}/model_saves/top_k_seeds.json", "r") as f:
            saved = json.load(f)
        base_model_path = saved["base_model_path"]
        top_k_perturbs = [
            candidate_from_saved_model({**m, "sigma": m.get("sigma", saved.get("sigma"))})
            for m in saved["top_k_models"]
        ]
        top_k_rewards = [m.get("train_reward") or 0.0 for m in saved["top_k_models"]]

        # Load previous results for base accuracies
        with open(f"{args.resume_dir}/results.json", "r") as f:
            prev_results = json.load(f)
        base_train, base_test = prev_results["base_train_accuracy"], prev_results["base_test_accuracy"]
        best_sigma = saved.get("best_sigma", prev_results.get("best_sigma"))
        sampling_results = top_k_perturbs

        logging_dir = f"{args.experiment_dir}/{args.dataset}_resume_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        model_saves_dir = f"{logging_dir}/model_saves"
        os.makedirs(model_saves_dir, exist_ok=True)
        
        print(f"Resumed from: {args.resume_dir}")
        print(f"Base model: {base_model_path}")
        print(f"Loaded {len(top_k_perturbs)} perturbations")
    else:
        # Training mode: setup directories and save model
        logging_dir = f"{args.experiment_dir}/{args.dataset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        model_saves_dir = f"{logging_dir}/model_saves"
        os.makedirs(model_saves_dir, exist_ok=True)
    
    with open(f"{logging_dir}/args.json", "w") as f:
        json.dump(vars(args), f, indent=4)
    
    # Load data
    train_datas, test_datas = load_data(handler, args)
    
    if not is_resume:
        base_model_path = args.model_name
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    
    is_instruct_model = any(x in args.model_name.lower() for x in ['instruct', 'chat', 'it'])
    
    def format_prompt(messages):
        if is_instruct_model and tokenizer.chat_template:
            return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return "\n".join(m["content"] for m in messages) + "\n"
    
    train_prompts = [format_prompt(d["messages"]) for d in train_datas]
    test_prompts = [format_prompt(d["messages"]) for d in test_datas]
    sampling_params = SamplingParams(temperature=0.0, seed=args.global_seed, max_tokens=max_tokens)
    
    # Launch engines
    engines, pgs = launch_engines(args.num_engines, base_model_path, precision=args.precision, tensor_parallel_size=args.tp)
    
    try:
        if not is_resume:
            base_train, base_test = evaluate_base_model(
                engines, handler, train_prompts, test_prompts, train_datas, test_datas, sampling_params)
            
            # Perturbation sampling
            sampling_results, best_sigma = run_sampling(
                args, engines, handler, train_prompts, train_datas, sampling_params)

            # Selection: Get top-k by sorting all results by score
            print(f"\n{'='*60}\nSELECTION\n{'='*60}")
            sorted_perturbs = sorted(sampling_results, key=candidate_train_reward, reverse=True)
            top_k_perturbs = sorted_perturbs[:args.max_top_k]
            top_k_rewards = [float(candidate["train_reward"]) for candidate in top_k_perturbs]

            print(f"Selected top-{args.max_top_k} from {args.population_size} perturbations")
            print(f"\n=== Top-{args.max_top_k} Perturbations ===")
            for i, candidate in enumerate(sorted_perturbs[:10]):
                print(f"  {i+1}. {format_candidate(candidate)}")
        else:
            sorted_perturbs = sorted(top_k_perturbs, key=lambda x: candidate_train_reward(x, default=0.0), reverse=True)
            print(f"\n=== Loaded Top-{len(top_k_perturbs)} Perturbations ===")
            for i, candidate in enumerate(top_k_perturbs[:10]):
                print(f"  {i+1}. {format_candidate(candidate)}")

        single_model_results = run_single_model_evaluation(
            args, engines, handler, test_prompts, test_datas, sorted_perturbs, sampling_params, base_test)

        # Ensemble evaluation
        if args.eval_ensemble:
            ensemble_results = run_ensemble_evaluation(
                args, engines, handler, test_prompts, test_datas, top_k_perturbs, sampling_params, base_test)
        else:
            print(f"\n{'='*60}\nENSEMBLE EVALUATION SKIPPED\n{'='*60}")
            ensemble_results = {}

        save_results(args, logging_dir, model_saves_dir, base_model_path, handler,
                    base_train, base_test, top_k_perturbs, top_k_rewards,
                    ensemble_results, sampling_results, best_sigma, single_model_results)
    
    finally:
        cleanup_engines(engines, pgs)


if __name__ == "__main__":
    args = parse_args()
    main(args)
