from src.dataset import BiomassDataset
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

ds = BiomassDataset(
    csv_path="data/processed/train_wide.csv",
    image_root="data/raw",   # ✅ FIXED
    transform=transform
)

sample = ds[0]
print(sample["image"].shape)
print(sample["targets"])
