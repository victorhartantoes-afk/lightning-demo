import lightning as L
import torch
from torch import Tensor, nn, optim, utils
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

SEED = 42


def build_encoder() -> nn.Sequential:
    return nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))


def build_decoder() -> nn.Sequential:
    return nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))


class LitAutoEncoder(L.LightningModule):
    def __init__(self, encoder: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        x, _ = batch
        x = x.view(x.size(0), -1)
        x_hat = self.decoder(self.encoder(x))
        loss = nn.functional.mse_loss(x_hat, x)
        self.log("train_loss", loss)
        return loss

    def configure_optimizers(self) -> optim.Optimizer:
        return optim.Adam(self.parameters(), lr=1e-3)


def make_train_loader(data_dir: str = "data", batch_size: int = 64) -> utils.data.DataLoader:
    dataset = MNIST(data_dir, download=True, transform=ToTensor())
    return utils.data.DataLoader(dataset, batch_size=batch_size)


def main() -> None:
    L.seed_everything(SEED, workers=True)
    model = LitAutoEncoder(build_encoder(), build_decoder())
    trainer = L.Trainer(limit_train_batches=100, max_epochs=1)
    trainer.fit(model=model, train_dataloaders=make_train_loader())


if __name__ == "__main__":
    main()