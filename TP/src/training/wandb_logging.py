"""Optional logging to Weights & Biases (https://wandb.ai).

Every function does nothing when run is None, so a notebook can call them in any case:
wandb is imported only when init_wandb is called with enabled=True.
"""
from .engine import storable_config


def init_wandb(enabled, project, config, name=None):
    """Start a wandb run if enabled, else return None.

    The first time, wandb asks for the API key of your account (https://wandb.ai/authorize),
    unless you ran `wandb login` in a terminal before.
    """
    if not enabled:
        return None
    import wandb
    return wandb.init(project=project, name=name, config=storable_config(config), reinit="finish_previous")


def log_epoch(run, epoch, train_loss, train_metrics, val_loss, val_metrics):
    """Log the losses and metrics of one epoch: curves train/... and val/... in the wandb dashboard."""
    if run is None:
        return
    log = {"epoch": epoch, "train/loss": train_loss, "val/loss": val_loss}
    log.update({f"train/{k}": v for k, v in train_metrics.items()})
    log.update({f"val/{k}": v for k, v in val_metrics.items()})
    run.log(log, step=epoch)


def log_figure(run, key, fig):
    """Log a matplotlib figure (e.g. returned by plot_predictions) as an image."""
    if run is None:
        return
    import wandb
    run.log({key: wandb.Image(fig)})


def finish_wandb(run):
    """Close the run: everything is uploaded."""
    if run is not None:
        run.finish()
