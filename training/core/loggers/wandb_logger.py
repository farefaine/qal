"""
Weights & Biases utilities for tracking transformer training.
Provides clean abstractions for logging metrics, samples, and model artifacts.
"""

import os
import wandb
import torch
from typing import Callable, Dict, Optional, Any, List, Tuple


def _is_wandb_active() -> bool:
    """Check if wandb is initialized and not in disabled mode."""
    if wandb.run is None:
        return False
    # Check for disabled mode (attribute varies by wandb version)
    return not getattr(wandb.run, 'disabled', False)


def init_wandb(
    project_name: str,
    run_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None,
    notes: Optional[str] = None,
    resume: Optional[str] = None,
    run_id: Optional[str] = None,
):
    """
    Initialize a wandb run with configuration tracking.
    
    Args:
        project_name: Name of the wandb project
        run_name: Optional name for this run (auto-generated if None)
        config: Dictionary of hyperparameters and configuration
        tags: List of tags for organizing runs
        notes: Optional notes about this run
        resume: Resume behavior ('allow', 'must', 'never', or None)
        run_id: ID of an earlier run to continue
    
    Returns:
        wandb run object
    
    Example:
        config = {
            'model': model_cfg,
            'training': train_cfg,
            'architecture': 'GPT',
            'vocab_size': tokenizer.get_vocab_size()
        }
        run = init_wandb('tigrinya-lm', config=config, tags=['gpt', 'medium'])
    """
    run = wandb.init(
        project=project_name,
        name=run_name,
        config=config,
        tags=tags,
        notes=notes,
        resume=resume,
        id=run_id,
    )
    
    return run


def log_metrics(
    metrics: Dict[str, float],
    step: Optional[int] = None,
    commit: bool = True
):
    """
    Log metrics to wandb.
    
    Args:
        metrics: Dictionary of metric name -> value
        step: Optional step number (uses wandb's internal counter if None)
        commit: Whether to commit this log (set False if batching multiple logs)
    
    Example:
        log_metrics({
            'train/loss': 2.45,
            'train/perplexity': 11.6,
            'val/loss': 2.51,
            'val/perplexity': 12.3,
            'learning_rate': 0.0003,
            'tokens_seen': 1024000
        }, step=global_step)
    """
    if not _is_wandb_active():
        return
    wandb.log(metrics, step=step, commit=commit)


def log_generated_samples(
    samples: List[str],
    prompts: List[str],
    step: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None
):
    """
    Log generated text samples to wandb as a formatted table.
    
    Args:
        samples: List of generated text strings
        prompts: List of prompt strings used for generation
        step: Optional step number
        temperature: Temperature used for generation
        top_p: Top-p value used
        top_k: Top-k value used
    
    Example:
        prompts = ["ኣብ ገለ እዋን", "ወዲ 10 ዓመት"]
        samples = ["ኣብ ገለ እዋን ሓደ ሰብ ነበረ...", "ወዲ 10 ዓመት ምስ ኮነ..."]
        log_generated_samples(samples, prompts, step=1000, temperature=0.9)
    """
    if not _is_wandb_active():
        return

    # Create a table with prompts and generations
    table = wandb.Table(columns=["Prompt", "Generated", "Temperature", "Top-p", "Top-k"])
    
    for prompt, sample in zip(prompts, samples):
        table.add_data(
            prompt,
            sample,
            temperature if temperature is not None else "N/A",
            top_p if top_p is not None else "N/A",
            top_k if top_k is not None else "N/A"
        )
    
    wandb.log({"generated_samples": table}, step=step)


def log_system_metrics(device: torch.device, step: Optional[int] = None):
    """
    Log system metrics like GPU/CPU memory usage.
    
    Args:
        device: Torch device
        step: Optional step number
    """
    if not _is_wandb_active():
        return
    
    metrics = {}
    
    if device.type == 'cuda':
        metrics['system/gpu_memory_allocated_gb'] = torch.cuda.memory_allocated() / 1e9
        metrics['system/gpu_memory_reserved_gb'] = torch.cuda.memory_reserved() / 1e9
        metrics['system/gpu_peak_memory_gb'] = torch.cuda.max_memory_allocated() / 1e9
    elif device.type == 'mps':
        metrics['system/mps_memory_allocated_gb'] = torch.mps.current_allocated_memory() / 1e9
    
    if metrics:
        wandb.log(metrics, step=step, commit=False)


def upload_best_checkpoint(
    checkpoint_path: str,
    artifact_name: str = "best-checkpoint",
    metadata: Optional[Dict[str, Any]] = None,
    delete_previous: bool = True,
    aliases: Optional[List[str]] = None,
):
    """
    Upload a checkpoint to wandb, then delete its previous versions to save storage.

    Old versions are deleted only after wandb confirms the new one, so a failed upload never leaves
    wandb without a checkpoint. This waits for the upload to finish, which pauses training. A failed
    upload only prints a warning: the local checkpoint is the primary copy, and it should not
    end a training run.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        artifact_name: Name for the artifact (use consistent name to track versions)
        metadata: Additional metadata (val_loss, epoch, etc.)
        delete_previous: If True, delete previous versions to save storage space
        aliases: Aliases for the new version (default: latest and best)
    
    Example:
        upload_best_checkpoint(
            "checkpoints/best_model.pth",
            metadata={'val_loss': 2.34, 'epoch': 10, 'global_steps': 5000}
        )
    """
    if not _is_wandb_active():
        print("Warning: wandb run not initialized, skipping checkpoint upload")
        return

    try:
        artifact = wandb.Artifact(
            name=artifact_name,
            type="model",
            metadata=metadata or {}
        )
        artifact.add_file(checkpoint_path)
        logged = wandb.log_artifact(artifact, aliases=aliases or ["latest", "best"])
        logged.wait()
        print(f"Uploaded checkpoint to wandb: {artifact_name}:{logged.version}")
    except Exception as e:
        print(f"Warning: checkpoint upload to wandb failed: {e}")
        return

    if delete_previous:
        _delete_other_versions(artifact_name, keep_version=logged.version)


def _delete_other_versions(artifact_name: str, keep_version: str) -> None:
    """Delete every version of an artifact except one. Failures only print a warning."""
    try:
        path = f"{wandb.run.entity}/{wandb.run.project}/{artifact_name}"
        for version in wandb.Api().artifact_collection("model", path).artifacts():
            if version.version != keep_version:
                version.delete(delete_aliases=True)
                print(f"Deleted old checkpoint version: {version.name}")
    except Exception as e:
        print(f"Warning: could not delete old checkpoint versions: {e}")


def download_best_checkpoint(
    project_name: str,
    artifact_name: str = "best-checkpoint",
    download_dir: str = "checkpoints",
    entity: Optional[str] = None
) -> Optional[str]:
    """
    Download the best checkpoint from wandb for resumption.
    
    Args:
        project_name: Name of the wandb project
        artifact_name: Name of the artifact to download
        download_dir: Directory to download the checkpoint to
        entity: wandb entity (username or team). If None, uses default entity.
    
    Returns:
        Path to downloaded checkpoint, or None if not found
    
    Example:
        checkpoint_path = download_best_checkpoint(
            project_name="tigrinya-lm",
            download_dir="checkpoints/resumed"
        )
        if checkpoint_path:
            load_checkpoint(checkpoint_path, model, optimizer, device)
    """
    try:
        api = wandb.Api()
        
        # Build artifact path
        if entity is None:
            entity = api.default_entity
        
        artifact_path = f"{entity}/{project_name}/{artifact_name}:latest"
        
        print(f"Attempting to download checkpoint from wandb: {artifact_path}")
        artifact = api.artifact(artifact_path)
        
        # Download to specified directory
        os.makedirs(download_dir, exist_ok=True)
        artifact_dir = artifact.download(root=download_dir)
        
        # The artifact's own file list, since the directory may hold other checkpoints too
        for f in artifact.manifest.entries:
            if f.endswith(('.pt', '.pth')):
                checkpoint_path = os.path.join(artifact_dir, f)
                print(f"Downloaded checkpoint from wandb: {checkpoint_path}")
                print(f"Checkpoint metadata: {artifact.metadata}")
                return checkpoint_path
        
        print("Warning: Downloaded artifact but no checkpoint file found")
        return None
        
    except wandb.errors.CommError as e:
        print(f"No checkpoint found in wandb (artifact may not exist yet): {e}")
        return None
    except Exception as e:
        print(f"Failed to download checkpoint from wandb: {e}")
        return None


def download_run_checkpoint(project_name: str, run_name: str, download_dir: str) -> Optional[str]:
    """
    Download a run's checkpoint from wandb: its final one if it has one, or else its best.

    Args:
        project_name: Name of the wandb project
        run_name: Name of the run
        download_dir: Directory to download the checkpoint to

    Returns:
        Path to the downloaded checkpoint, or None if the run has none
    """
    for artifact_name in (f"final-{run_name}", f"best-{run_name}"):
        path = download_best_checkpoint(project_name, artifact_name, download_dir)
        if path:
            return path
    return None


def finish_run():
    """Finish the current wandb run."""
    wandb.finish()


def setup_wandb(
    cfg,
    run_name: str,
    tokenizer,
    plan,
    state,
    checkpoint_dir: str,
    notes_prefix: str,
    batch_description: str,
    tags: List[str],
    extra_config: Optional[Dict[str, Any]] = None,
    allowed: bool = True,
    log: Callable = print,
) -> Tuple[bool, bool]:
    """
    Start the wandb run of a training session, if the config enables it.

    Args:
        cfg: RunConfig
        run_name: Name of this run
        tokenizer: Tokenizer
        plan: TrainingPlan
        state: TrainingState. A resumed run continues the wandb run it holds, and a new one is recorded.
        checkpoint_dir: Checkpoint directory of this run
        notes_prefix: Start of the run notes, such as "Single GPU training"
        batch_description: How to show the batch size in the run notes
        tags: Run tags
        extra_config: More values to record in the run config
        allowed: False to keep wandb off regardless of the config
        log: Print function

    Returns:
        (use_wandb, upload_checkpoints)
    """
    train_cfg = cfg.train
    use_wandb = train_cfg['logging'].get('use_wandb', False) and allowed
    # Checkpoint files go to wandb only if asked; the local checkpoint folder is the primary copy
    upload_checkpoints = use_wandb and train_cfg['logging'].get('upload_checkpoints', False)

    if not use_wandb:
        log("│  W&B: disabled")
        return use_wandb, upload_checkpoints

    m_cfg = cfg.model['model']
    data_cfg = train_cfg['data']
    notes = (
        f"{notes_prefix} | "
        f"Model: {m_cfg['n_layers']}L/{m_cfg['n_heads']}H/{m_cfg['emb_dim']}D | "
        f"Context: {data_cfg['max_length']} (stride: {data_cfg['stride']}) | "
        f"Batch: {batch_description} | "
        f"Vocab: {cfg.tokenizer['tokenizer']['vocab_size']//1000}k"
    )
    config = {
        'model': m_cfg,
        'training': train_cfg['training'],
        'data': data_cfg,
        'optimizer': train_cfg['optimizer'],
        'scheduler': train_cfg['scheduler'],
        'checkpointing': train_cfg['checkpointing'],
        'architecture': 'GPT',
        'vocab_size': tokenizer.get_vocab_size(),
        'max_length': data_cfg['max_length'],
        'stride': data_cfg['stride'],
        'total_steps': plan.total_steps,
        'warmup_steps': plan.warmup_steps,
        'checkpoint_dir': checkpoint_dir,
        **(extra_config or {}),
    }
    run = init_wandb(
        project_name=train_cfg['logging']['wandb_project'],
        run_name=run_name,
        config=config,
        tags=tags,
        notes=notes,
        resume='allow' if state.wandb_run_id else None,
        run_id=state.wandb_run_id,
    )
    state.wandb_run_id = run.id
    log(f"│  W&B: {train_cfg['logging']['wandb_project']}")

    return use_wandb, upload_checkpoints
