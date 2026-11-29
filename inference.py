import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image, ImageFilter, ImageOps

mode = sys.argv[1]  # 'generate' эсвэл 'transform'

Z_DIM = 100
FEATURES_GEN = 64
CHANNELS_IMG = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Generator(nn.Module):
    def __init__(self, z_dim, channels_img, features_g):
        super(Generator, self).__init__()
        self.gen = nn.Sequential(
            nn.ConvTranspose2d(z_dim, features_g * 32, 4, 1, 0, bias=False),
            nn.BatchNorm2d(features_g * 32),
            nn.ReLU(True),
            nn.ConvTranspose2d(features_g * 32, features_g * 16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features_g * 16),
            nn.ReLU(True),
            nn.ConvTranspose2d(features_g * 16, features_g * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features_g * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(features_g * 8, features_g * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features_g * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(features_g * 4, features_g * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features_g * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(features_g * 2, channels_img, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.gen(x)

gen = Generator(Z_DIM, CHANNELS_IMG, FEATURES_GEN).to(DEVICE)
gen.load_state_dict(torch.load("wgan_generator_128x128.pth", map_location=DEVICE))
gen.eval()

if mode == "generate":
    output_image_path = sys.argv[2]
    with torch.no_grad():
        z = torch.randn(1, Z_DIM, 1, 1, device=DEVICE)
        art = gen(z)
        save_image(art * 0.5 + 0.5, output_image_path)

    img = Image.open(output_image_path).convert("RGB")
    img = img.resize((512, 512), Image.Resampling.BICUBIC)
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    img.save(output_image_path)

elif mode == "transform":
    input_image_path = sys.argv[2]
    output_image_path = sys.argv[3]

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    target_img = Image.open(input_image_path).convert("RGB")
    target_tensor = transform(target_img).unsqueeze(0).to(DEVICE)

    z = torch.randn(1, Z_DIM, 1, 1, device=DEVICE, requires_grad=True)
    optimizer = optim.Adam([z], lr=0.1)
    criterion = nn.MSELoss()

    for step in range(60):
        optimizer.zero_grad()
        generated = gen(z)
        loss = criterion(generated, target_tensor) + 0.02 * torch.mean(z ** 2)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_art = gen(z)
        save_image(final_art * 0.5 + 0.5, output_image_path)

    # 1. Моделиос гарсан уран зургийн өнгөний бүтцийг гаргана
    art_img = Image.open(output_image_path).convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)

    # 2. Эх зургийг уран зургийн бийрийн таталт шиг болгож бэлдэнэ (Posterize + Smooth)
    orig_img = target_img.resize((512, 512), Image.Resampling.BICUBIC)
    painterly_orig = ImageOps.posterize(orig_img, bits=4)
    painterly_orig = painterly_orig.filter(ImageFilter.SMOOTH_MORE)

    # 3. WGAN-ий бүтэцтэй уусгаад хүрээг нь тодруулна
    blended = Image.blend(painterly_orig, art_img, alpha=0.45)
    blended = blended.filter(ImageFilter.UnsharpMask(radius=3, percent=180, threshold=2))
    blended.save(output_image_path)