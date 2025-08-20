import torch
import pytorch_lightning as pl
from hydra import initialize, compose
from src.models.ecapa_sr import ECAPA_SR_Model
from src.data.dataset import SRDataset

def main():
    with initialize(config_path="../configs"):
        cfg = compose(config_name="train.yaml")

    train_ds = SRDataset(cfg.data.train_manifest, duration=cfg.data.duration)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)

    model = ECAPA_SR_Model(cfg)

    trainer = pl.Trainer(
        max_epochs=cfg.epochs,
        accelerator="gpu",
        devices=1,
        log_every_n_steps=cfg.log_interval
    )
    trainer.fit(model, train_loader)

if __name__ == "__main__":
    main()
