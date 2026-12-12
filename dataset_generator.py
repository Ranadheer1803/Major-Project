"""
Synthetic Ultrasound Dataset & Sample Generator with Tumor Staging
AI-Based Ovarian Tumor Classification System (BEC785 Phase 1)

Generates realistic B-mode ultrasound images across 4 diagnostic stages:
1. benign: Well-circumscribed, thin-walled, smooth cystic structures with posterior enhancement (Stage 0)
2. early_stage: Small localized lesion, single thin septation, focal mural thickening / micro-bud (Stage I)
3. moderate_stage: Intermediate multilocular lesion, distinct septations, moderate papillary projections, partial shadowing (Stage II)
4. extreme_stage: Large invasive irregular mass, thick nodular septa, prominent excrescences, microcalcifications, deep shadowing (Stage III/IV)

Creates train/val/test directory layout:
  dataset/
    train/ (benign, early_stage, moderate_stage, extreme_stage)
    val/   (benign, early_stage, moderate_stage, extreme_stage)
    test/  (benign, early_stage, moderate_stage, extreme_stage)
"""

import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def generate_ultrasound_base(width=320, height=320):
    """Generates a realistic B-mode ultrasound background with speckle noise & acoustic gain curve."""
    # Tissue speckle noise matrix
    np.random.seed()
    speckle = np.random.gamma(shape=2.0, scale=30.0, size=(height, width)).astype(np.float32)
    
    # Depth attenuation (ultrasound signal fades with depth)
    y_coords = np.linspace(0.4, 1.0, height)[:, None]
    attenuation = np.exp(-1.2 * y_coords)
    speckle = speckle * attenuation
    
    # Sector transducer mask (fan shape)
    mask = np.zeros((height, width), dtype=np.float32)
    cx, cy = width // 2, -height // 4
    y, x = np.ogrid[:height, :width]
    dist = np.sqrt((x - cx)**2 + (y - cy)**2)
    angle = np.abs(np.arctan2(x - cx, y - cy))
    
    # Fan mask criteria
    fan_mask = (dist > height * 0.3) & (dist < height * 1.15) & (angle < 0.65)
    mask[fan_mask] = 1.0
    
    # Smooth edges of transducer fan
    mask = np.array(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=3))) / 255.0
    
    ultrasound_bg = speckle * mask
    ultrasound_bg = np.clip(ultrasound_bg, 0, 255).astype(np.uint8)
    
    return Image.fromarray(ultrasound_bg).convert("RGB"), mask


def add_benign_features(image, mask_fan):
    """
    Benign / Stage 0:
    Smooth cystic lesion, thin hyperechoic wall, pure anechoic fluid void, posterior acoustic enhancement.
    No solid components, no septations, no calcifications.
    """
    draw = ImageDraw.Draw(image)
    w, h = image.size
    
    cx = w // 2 + random.randint(-25, 25)
    cy = int(h * 0.52) + random.randint(-20, 20)
    rx = random.randint(40, 58)
    ry = random.randint(40, 58)
    
    # Posterior acoustic enhancement (bright beam region behind fluid-filled cyst)
    enhancement_x1 = max(cx - rx + 6, w // 4)
    enhancement_x2 = min(cx + rx - 6, 3 * w // 4)
    enhancement_bbox = [enhancement_x1, cy + ry - 4, enhancement_x2, min(h - 5, cy + ry + 85)]
    draw.rectangle(enhancement_bbox, fill=(150, 155, 160))

    # Smooth, thin hyperechoic capsule wall (bright thin border)
    wall_bbox = [cx - rx - 4, cy - ry - 4, cx + rx + 4, cy + ry + 4]
    draw.ellipse(wall_bbox, fill=(215, 220, 225))
    
    # Anechoic fluid interior (dark acoustic void)
    lesion_bbox = [cx - rx, cy - ry, cx + rx, cy + ry]
    draw.ellipse(lesion_bbox, fill=(18, 20, 22))
    
    # Soft Gaussian blur to simulate acoustic point spread function
    return image.filter(ImageFilter.GaussianBlur(radius=1.5))


def add_early_stage_features(image, mask_fan):
    """
    Early Stage Tumor / Stage I:
    Localized small-to-moderate lesion, slightly thickened hyperechoic capsule wall,
    focal mural thickening or single tiny micro-papillary projection (<4mm),
    single thin septation, low-level internal echoes, subtle posterior enhancement.
    """
    draw = ImageDraw.Draw(image)
    w, h = image.size
    
    cx = w // 2 + random.randint(-25, 25)
    cy = int(h * 0.52) + random.randint(-20, 20)
    rx = random.randint(34, 46)
    ry = random.randint(34, 46)
    
    # Subtle posterior enhancement
    enhancement_x1 = max(cx - rx + 8, w // 4)
    enhancement_x2 = min(cx + rx - 8, 3 * w // 4)
    enhancement_bbox = [enhancement_x1, cy + ry - 2, enhancement_x2, min(h - 5, cy + ry + 50)]
    draw.rectangle(enhancement_bbox, fill=(110, 115, 120))
    
    # Slightly thickened capsule wall (5-6px thickness)
    wall_bbox = [cx - rx - 6, cy - ry - 6, cx + rx + 6, cy + ry + 6]
    draw.ellipse(wall_bbox, fill=(205, 210, 215))
    
    # Hypoechoic fluid interior with subtle cellular debris
    lesion_bbox = [cx - rx, cy - ry, cx + rx, cy + ry]
    draw.ellipse(lesion_bbox, fill=(35, 38, 42))
    
    # Single thin internal septation (<2px)
    sept_angle = random.uniform(-0.6, 0.6)
    s_x1 = cx - int(rx * 0.8 * np.cos(sept_angle))
    s_y1 = cy - int(ry * 0.8 * np.sin(sept_angle))
    s_x2 = cx + int(rx * 0.8 * np.cos(sept_angle))
    s_y2 = cy + int(ry * 0.8 * np.sin(sept_angle))
    draw.line([s_x1, s_y1, s_x2, s_y2], fill=(185, 190, 195), width=2)
    
    # Single tiny micro-papillary projection (early focal nodule)
    bud_angle = random.uniform(0, 2 * np.pi)
    bud_x = cx + int((rx - 6) * np.cos(bud_angle))
    bud_y = cy + int((ry - 6) * np.sin(bud_angle))
    bud_r = random.randint(4, 7)
    draw.ellipse([bud_x - bud_r, bud_y - bud_r, bud_x + bud_r, bud_y + bud_r], fill=(175, 180, 185))
    
    return image.filter(ImageFilter.GaussianBlur(radius=1.5))


def add_moderate_stage_features(image, mask_fan):
    """
    Moderate Stage Tumor / Stage II:
    Intermediate multilocular cystic-solid lesion, multiple distinct septations (2-3),
    2-3 solid papillary excrescences (8-14px), mixed intermediate echogenicity,
    moderate acoustic attenuation / partial shadowing behind solid nodules.
    """
    draw = ImageDraw.Draw(image)
    w, h = image.size
    
    cx = w // 2 + random.randint(-25, 25)
    cy = int(h * 0.52) + random.randint(-20, 20)
    rx = random.randint(48, 64)
    ry = random.randint(48, 64)
    
    # Moderate localized acoustic shadowing behind solid component
    shadow_x1 = cx - random.randint(10, 20)
    shadow_x2 = cx + random.randint(10, 20)
    shadow_bbox = [shadow_x1, cy + ry // 2, shadow_x2, min(h - 5, cy + ry + 80)]
    draw.rectangle(shadow_bbox, fill=(20, 22, 25))
    
    # Irregular outer capsule wall
    wall_bbox = [cx - rx - 7, cy - ry - 7, cx + rx + 7, cy + ry + 7]
    draw.ellipse(wall_bbox, fill=(200, 205, 210))
    
    # Multilocular interior with mixed echogenic fluid
    lesion_bbox = [cx - rx, cy - ry, cx + rx, cy + ry]
    draw.ellipse(lesion_bbox, fill=(45, 48, 52))
    
    # 2-3 distinct internal septations
    for _ in range(random.randint(2, 3)):
        a = random.uniform(0, np.pi)
        p1 = (cx + int(rx * 0.85 * np.cos(a)), cy + int(ry * 0.85 * np.sin(a)))
        p2 = (cx - int(rx * 0.85 * np.cos(a)), cy - int(ry * 0.85 * np.sin(a)))
        draw.line([p1, p2], fill=(210, 215, 220), width=random.randint(3, 4))
        
    # 2-3 distinct solid papillary excrescences
    for _ in range(random.randint(2, 3)):
        pa = random.uniform(0, 2 * np.pi)
        px = cx + int((rx - 10) * np.cos(pa))
        py = cy + int((ry - 10) * np.sin(pa))
        pr = random.randint(8, 14)
        draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(160, 165, 170))
        # Internal echogenic texture in nodule
        draw.ellipse([px - pr//2, py - pr//2, px + pr//2, py + pr//2], fill=(195, 200, 205))
        
    return image.filter(ImageFilter.GaussianBlur(radius=1.5))


def add_extreme_stage_features(image, mask_fan):
    """
    Extreme Stage Tumor / Stage III & IV:
    Large invasive irregular solid mass, non-spherical polygon with jagged spiculations,
    thick nodular septations (5-8px), multiple prominent solid papillary excrescences,
    bright hyperechoic microcalcifications, deep posterior acoustic shadowing bands,
    simulated surrounding ascites/peritoneal fluid disruption.
    """
    draw = ImageDraw.Draw(image)
    w, h = image.size
    
    cx = w // 2 + random.randint(-25, 25)
    cy = int(h * 0.52) + random.randint(-20, 20)
    
    # Deep posterior acoustic shadowing bands (sound blocked by dense solid carcinoma)
    for _ in range(2):
        s_mid = cx + random.randint(-30, 30)
        s_width = random.randint(16, 28)
        shadow_bbox = [s_mid - s_width // 2, cy + 10, s_mid + s_width // 2, min(h - 5, cy + 130)]
        draw.rectangle(shadow_bbox, fill=(8, 10, 12))
        
    # Surrounding irregular ascites / fluid pocket crescent (simulating peritoneal spread)
    ascites_bbox = [cx - 85, cy - 75, cx + 85, cy + 85]
    draw.arc(ascites_bbox, start=30, end=150, fill=(15, 17, 20), width=12)

    # Solid irregular invasive mass (10-14 vertex polygon with high radial jitter)
    num_points = random.randint(10, 14)
    points = []
    base_r = random.randint(62, 85)
    for i in range(num_points):
        angle = (2 * np.pi / num_points) * i
        r = base_r + random.randint(-25, 28)
        px = cx + int(r * np.cos(angle))
        py = cy + int(r * np.sin(angle))
        points.append((px, py))
        
    # Dense irregular solid mass
    draw.polygon(points, fill=(125, 130, 136))
    
    # Thick nodular septations & dense fibrovascular cores
    for _ in range(random.randint(4, 6)):
        p1 = (cx + random.randint(-base_r // 2, base_r // 2), cy + random.randint(-base_r // 2, base_r // 2))
        p2 = (cx + random.randint(-base_r, base_r), cy + random.randint(-base_r, base_r))
        draw.line([p1, p2], fill=(225, 230, 235), width=random.randint(5, 8))
        
    # Multiple prominent papillary projections / solid internal excrescences
    for _ in range(random.randint(4, 7)):
        nx = cx + random.randint(-base_r // 2, base_r // 2)
        ny = cy + random.randint(-base_r // 2, base_r // 2)
        nr = random.randint(12, 22)
        draw.ellipse([nx - nr, ny - nr, nx + nr, ny + nr], fill=(190, 195, 200))
        # Solid center
        draw.ellipse([nx - nr//2, ny - nr//2, nx + nr//2, ny + nr//2], fill=(220, 225, 230))

    # Hyperechoic microcalcifications (bright punctate white foci)
    for _ in range(random.randint(8, 14)):
        mc_x = cx + random.randint(-base_r + 12, base_r - 12)
        mc_y = cy + random.randint(-base_r + 12, base_r - 12)
        draw.ellipse([mc_x - 2, mc_y - 2, mc_x + 2, mc_y + 2], fill=(255, 255, 255))
        
    return image.filter(ImageFilter.GaussianBlur(radius=1.5))


DIAGNOSTIC_CLASSES = ["benign", "early_stage", "moderate_stage", "extreme_stage"]


def generate_dataset(output_dir="dataset", samples_per_class={"train": 200, "val": 45, "test": 45}):
    """
    Generates structured ultrasound dataset with 4 diagnostic stages:
    - benign (Stage 0)
    - early_stage (Stage I)
    - moderate_stage (Stage II)
    - extreme_stage (Stage III/IV)
    """
    print(f"Generating synthetic staged ultrasound dataset into: '{output_dir}'")
    
    total_generated = 0
    for split, count in samples_per_class.items():
        for cls in DIAGNOSTIC_CLASSES:
            split_cls_dir = os.path.join(output_dir, split, cls)
            os.makedirs(split_cls_dir, exist_ok=True)
            
            for i in range(count):
                img, mask = generate_ultrasound_base(320, 320)
                if cls == "benign":
                    img = add_benign_features(img, mask)
                elif cls == "early_stage":
                    img = add_early_stage_features(img, mask)
                elif cls == "moderate_stage":
                    img = add_moderate_stage_features(img, mask)
                elif cls == "extreme_stage":
                    img = add_extreme_stage_features(img, mask)
                    
                file_path = os.path.join(split_cls_dir, f"{cls}_{split}_{i+1:03d}.png")
                img.save(file_path, "PNG")
                total_generated += 1
                
    print(f"✓ Staged dataset generation complete: {total_generated} images created across {len(DIAGNOSTIC_CLASSES)} classes.")
    return output_dir


def generate_sample_test_images(output_dir="sample_images"):
    """Generates sample staged ultrasound images for web application 1-click test drive."""
    os.makedirs(output_dir, exist_ok=True)
    samples = [
        ("sample_benign.png", "benign"),
        ("sample_early_stage.png", "early_stage"),
        ("sample_moderate_stage.png", "moderate_stage"),
        ("sample_extreme_stage.png", "extreme_stage"),
        ("sample_benign_2.png", "benign"),
        ("sample_early_stage_2.png", "early_stage"),
        ("sample_moderate_stage_2.png", "moderate_stage"),
        ("sample_extreme_stage_2.png", "extreme_stage"),
    ]
    for filename, cls in samples:
        img, mask = generate_ultrasound_base(320, 320)
        if cls == "benign":
            img = add_benign_features(img, mask)
        elif cls == "early_stage":
            img = add_early_stage_features(img, mask)
        elif cls == "moderate_stage":
            img = add_moderate_stage_features(img, mask)
        elif cls == "extreme_stage":
            img = add_extreme_stage_features(img, mask)
        path = os.path.join(output_dir, filename)
        img.save(path, "PNG")
    print(f"✓ Staged sample test images generated in '{output_dir}/'")


if __name__ == "__main__":
    generate_dataset()
    generate_sample_test_images()
