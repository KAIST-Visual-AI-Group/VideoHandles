import os
from jutils import imageutil
import json
import glob
import imageio.v3 as imageio
from tqdm import tqdm
import torch
import numpy as np
import torch
import torchvision
from PIL import Image
from lang_sam import LangSAM

BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.25
NMS_THRESHOLD = 0.8

def blend_images(rgb_image, gray_mask, alpha=0.5):
    rgb_image = rgb_image.convert("RGBA")
    gray_mask = gray_mask.convert("L")

    # Resize mask to match the RGB image size
    gray_mask = gray_mask.resize(rgb_image.size)

    # Normalize the mask to be in the range [0, 1]
    normalized_mask = np.array(gray_mask) / 255.0
    normalized_mask += 0.3
    normalized_mask = np.clip(normalized_mask, 0, 1)

    # Create a blended image
    blended_image = Image.new('RGBA', rgb_image.size)

    # Blend the images using the mask
    for x in range(rgb_image.width):
        for y in range(rgb_image.height):
            r, g, b, a = rgb_image.getpixel((x, y))
            mask_value = normalized_mask[y, x]
            blended_value = (
                int(r * (mask_value * alpha)),
                int(g * (mask_value * alpha)),
                int(b * (mask_value * alpha)),
                a
            )
            blended_image.putpixel((x, y), blended_value)

    # Convert the blended image to RGB for display
    blended_image_rgb = blended_image.convert('RGB')
    return blended_image_rgb

def crop_and_resize(img: torch.Tensor, size: int) -> torch.Tensor:
    if img.shape[-2] != img.shape[-1]:
        img = torchvision.transforms.functional.center_crop(img, min(img.shape[-2], img.shape[-1]))
    img = torchvision.transforms.functional.resize(img, size=(size, size), antialias=True)
    return img

def load_image(path: str) -> torch.Tensor:
    # img = Image.open(path)
    # img = img.convert('RGB')
    # img = torchvision.transforms.functional.pil_to_tensor(img)

    img = torch.from_numpy(imageio.imread(path))
    if img.dim() == 2:
        img = img[..., None]
    img = img.to(dtype=torch.float32)
    img = img.permute(2, 0, 1)
    img = img / 255.0
    return img

def save_image(img: torch.Tensor, path: str):
    # img = torchvision.transforms.functional.to_pil_image(img)
    # img.save(path)

    img = img.detach().cpu()
    img = img * 255.0
    img = img.permute(1, 2, 0)
    img = img.to(dtype=torch.uint8)
    if img.shape[-1] == 1:
        img = img[..., 0]
    imageio.imwrite(path, img.numpy())


def estimate_foreground(input_image_paths, foreground_prompts, output_paths, img_res=320):

    if len(input_image_paths) != len(foreground_prompts) or len(input_image_paths) != len(output_paths):
        raise ValueError('Length of input_image_paths, foreground_prompt_paths, and output_paths should be the same.')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    segmenter = LangSAM()
    segmenter.sam.model.to(device)
    segmenter.device = device
    
    pbar = tqdm(zip(input_image_paths, foreground_prompts, output_paths))
    for input_image_path, fg_prompt, output_path in pbar:
        # if os.path.exists(output_path):
        #     print(output_path, "skip")
        #     continue

        img = load_image(input_image_path).unsqueeze(dim=0)
        img = crop_and_resize(img=img, size=img_res)
        img = img.to(device)
        
        masks, boxes, prompts, logits = segmenter.predict(
            image_pil=torchvision.transforms.functional.to_pil_image(img[0]),
            text_prompt=fg_prompt, box_threshold=0.3)
        # del segmenter
        
        if not os.path.exists(os.path.dirname(output_path)):
            os.makedirs(os.path.dirname(output_path))
        try:
            fg_mask = masks[0, None, None, :, :].to(device=device, dtype=torch.float32)
            save_image(fg_mask[0], output_path)
        except:
            print(output_path, "failed")
        pbar.set_description(f"{output_path} saved.")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory containing extracted frame PNGs")
    parser.add_argument("--object_name", type=str, required=True,
                        help="Natural-language name of the object to segment (e.g. 'pool table')")
    parser.add_argument("--no_blend", action="store_true",
                        help="Skip saving the blended mask visualisation video")
    cli = parser.parse_args()

    INPUT_TOP_DIR = cli.input_dir
    obj_names = [cli.object_name]
    run_blend = not cli.no_blend

    input_image_paths = []
    foreground_prompts = []
    output_paths = []
    for i in range(len(obj_names)):
        in_paths = glob.glob(os.path.join(INPUT_TOP_DIR, "*.png"), recursive=False)
        in_paths = sorted(list(in_paths))
        fg_prompts = [obj_names[i] for _ in range(len(in_paths))]
        fg_name = obj_names[i].replace(" ", "_")
        out_paths = [os.path.join(os.path.dirname(path), f"sam-masks-{fg_name}", os.path.basename(path)) for path in in_paths]

        input_image_paths += in_paths
        foreground_prompts += fg_prompts
        output_paths += out_paths

    estimate_foreground(input_image_paths=input_image_paths, foreground_prompts=foreground_prompts, output_paths=output_paths)

    # blend mask visualisation
    if run_blend:
        for i in range(len(obj_names)):
            in_paths = glob.glob(os.path.join(INPUT_TOP_DIR, "*.png"), recursive=False)
            in_paths = sorted(list(in_paths))
            fg_name = obj_names[i].replace(" ", "_")
            out_paths = [os.path.join(os.path.dirname(path), f"sam-masks-{fg_name}", os.path.basename(path)) for path in in_paths]

            blend_img_list = []
            for j in range(len(in_paths)):
                img = Image.open(in_paths[j])
                mask_img = Image.open(out_paths[j])
                blend_img = blend_images(img, mask_img)
                blend_img_list.append(blend_img)
            imageutil.images2mp4(blend_img_list, os.path.join(os.path.dirname(out_paths[0]), "masked.mp4"))
            print(os.path.join(os.path.dirname(out_paths[0]), "masked.mp4"))
