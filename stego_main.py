import os
import math
import datetime
from typing import List, Dict

import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt

try:
    from skimage.metrics import structural_similarity as ssim
except Exception:
    ssim = None

# --------------------------
# CONFIG
# --------------------------
COVER_IMAGE_PATH = r"C:\Users\91810\OneDrive\Pictures\Desktop\stego\cover.jpg"

# Output filenames
OUT_ORIGINAL_PNG = "original_cover.png"
OUT_STEGO = "stego_image.jpg"
OUT_HIST = "histogram_comparison.png"
OUT_EXTRACTED_TEXT = "extracted_message.txt"

# Embedding parameters
LSB_PER_CHANNEL = 1
EMBED_CHANNEL_ORDER = ["R", "G", "B"]  # Embed in all channels

# Image processing options
RESIZE_TO = None
MAX_CHARS = 40000
USE_ENCRYPTION = True

# --------------------------
# UTILITIES
# --------------------------
def log(*args, **kwargs):
    print(*args, **kwargs)

def ensure_dir_exists(path: str):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def save_text_file(path: str, content: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

def load_image_pil(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.array(img).astype(np.uint8)

def save_image_pil(arr: np.ndarray, path: str):
    img = Image.fromarray(arr.astype(np.uint8))
    ensure_dir_exists(path)
    img.save(path)

# --------------------------
# MLEA
# --------------------------
class MLEA:
    def __init__(self, key_pattern: List[int] = None, block_size: int = 4):
        if key_pattern is None:
            key_pattern = [0xAA, 0x55, 0xCC, 0x33]
        self.key = np.array(key_pattern, dtype=np.uint8)
        self.block_size = block_size

    def encrypt(self, data: np.ndarray) -> np.ndarray:
        out = self._forward_block_xor(self._left_circular_shift(self._swap_nibbles(self._xor_with_key(data.copy())),2), self.block_size)
        return out

    def decrypt(self, data: np.ndarray) -> np.ndarray:
        out = self._xor_with_key(self._swap_nibbles(self._right_circular_shift(self._reverse_block_xor(data.copy(), self.block_size),2)))
        return out

    def _xor_with_key(self, arr: np.ndarray) -> np.ndarray:
        if len(arr) == 0: return arr.copy()
        k = np.tile(self.key, int(np.ceil(len(arr) / len(self.key))))[:len(arr)]
        return np.bitwise_xor(arr, k).astype(np.uint8)

    def _swap_nibbles(self, arr: np.ndarray) -> np.ndarray:
        return (((arr & 0x0F) << 4) | ((arr & 0xF0) >> 4)).astype(np.uint8)

    def _left_circular_shift(self, arr: np.ndarray, shift: int) -> np.ndarray:
        a = arr.astype(np.uint8)
        return (((a << shift) | (a >> (8 - shift))) & 0xFF).astype(np.uint8)

    def _right_circular_shift(self, arr: np.ndarray, shift: int) -> np.ndarray:
        a = arr.astype(np.uint8)
        return (((a >> shift) | (a << (8 - shift))) & 0xFF).astype(np.uint8)

    def _forward_block_xor(self, arr: np.ndarray, block_size: int) -> np.ndarray:
        if len(arr) < block_size: return arr.copy()
        res = arr.copy().astype(np.uint8)
        nblocks = len(res) // block_size
        for i in range(1, nblocks):
            s1 = (i-1)*block_size
            s2 = i*block_size
            res[s2:s2+block_size] = np.bitwise_xor(res[s2:s2+block_size], res[s1:s1+block_size])
        return res

    def _reverse_block_xor(self, arr: np.ndarray, block_size: int) -> np.ndarray:
        if len(arr) < block_size: return arr.copy()
        res = arr.copy().astype(np.uint8)
        nblocks = len(res) // block_size
        for i in range(nblocks-1,0,-1):
            s1=(i-1)*block_size
            s2=i*block_size
            res[s2:s2+block_size]=np.bitwise_xor(res[s2:s2+block_size],res[s1:s1+block_size])
        return res

# --------------------------
# LSB operations
# --------------------------
def message_to_bytes(msg: str) -> bytes:
    return msg.encode('utf-8')

def bytes_to_message(b: bytes) -> str:
    return b.decode('utf-8', errors='replace')

def bytes_to_bitstring(b: bytes) -> str:
    return ''.join(format(byte,'08b') for byte in b)

def bitstring_to_bytes(s: str) -> bytes:
    vals = [int(s[i:i+8],2) for i in range(0,len(s),8) if i+8<=len(s)]
    return bytes(vals)

def embed_lsb(cover: np.ndarray, bitstream: str, channels: List[str], lsb_per_channel: int = 1) -> np.ndarray:
    h,w,_=cover.shape
    pixels=h*w
    ch_map={"R":0,"G":1,"B":2}
    channels_idx=[ch_map[ch.upper()] for ch in channels]
    total_capacity_bits=pixels*len(channels_idx)*lsb_per_channel
    if len(bitstream) > total_capacity_bits:
        raise ValueError(f"Bitstream too large ({len(bitstream)} bits) for capacity {total_capacity_bits} bits.")
    flat=cover.reshape(-1,3)
    combined_len=pixels*len(channels_idx)
    combined=np.empty((combined_len,),dtype=np.uint8)
    for pix in range(pixels):
        for j,cidx in enumerate(channels_idx):
            combined[pix*len(channels_idx)+j]=flat[pix,cidx]
    bits_count=len(bitstream)
    if bits_count>0:
        bits_arr=np.fromiter((1 if ch=='1' else 0 for ch in bitstream),dtype=np.uint8,count=bits_count)
        prefix=combined[:bits_count]
        prefix=((prefix & 0xFE) | bits_arr).astype(np.uint8)
        combined[:bits_count]=prefix
    new_flat=flat.copy()
    for pix in range(pixels):
        for j,cidx in enumerate(channels_idx):
            new_flat[pix,cidx]=combined[pix*len(channels_idx)+j]
    return new_flat.reshape((h,w,3)).astype(np.uint8)

def extract_lsb(stego: np.ndarray, channels: List[str], expected_bits: int, lsb_per_channel: int = 1) -> str:
    h,w,_=stego.shape
    pixels=h*w
    ch_map={"R":0,"G":1,"B":2}
    channels_idx=[ch_map[ch.upper()] for ch in channels]
    combined_len=pixels*len(channels_idx)
    if expected_bits>combined_len*lsb_per_channel:
        raise ValueError("Requested more bits than capacity.")
    flat=stego.reshape(-1,3)
    combined=np.empty((combined_len,),dtype=np.uint8)
    for pix in range(pixels):
        for j,cidx in enumerate(channels_idx):
            combined[pix*len(channels_idx)+j]=flat[pix,cidx]
    bits=[str(int(combined[i]&1)) for i in range(expected_bits)]
    return ''.join(bits)

# --------------------------
# METRICS
# --------------------------
def calculate_metrics(cover: np.ndarray, stego: np.ndarray) -> Dict[str,float]:
    result={}
    a=cover.astype(np.float64)
    b=stego.astype(np.float64)
    mse_val=np.mean((a-b)**2)
    result["MSE"]=float(mse_val)
    result["RMSE"]=float(math.sqrt(mse_val)) if mse_val>=0 else 0.0
    result["PSNR"]=float('inf') if mse_val==0 else 20.0*math.log10(255.0/math.sqrt(mse_val))

    if ssim is not None:
        try:
            ss=ssim(a.astype(np.uint8),b.astype(np.uint8),multichannel=True,data_range=255)
            result["SSIM"]=float(ss)
        except: result["SSIM"]=0.0
    else:
        result["SSIM"]=None

    af=a.flatten()-a.flatten().mean()
    bf=b.flatten()-b.flatten().mean()
    denom=np.sqrt(np.sum(af*2)*np.sum(bf*2))
    result["NCC"]=float(np.sum(af*bf)/denom) if denom!=0 else 1.0
    result["MAE"]=float(np.mean(np.abs(a-b)))
    return result

# --------------------------
# VISUALS
# --------------------------
def save_histogram_comparison(cover: np.ndarray, stego: np.ndarray, out_path: str):
    fig, axes = plt.subplots(2,3,figsize=(14,7))
    labels=['Red','Green','Blue']
    for i in range(3):
        axes[0,i].hist(cover[:,:,i].flatten(), bins=256)
        axes[0,i].set_title(f'{labels[i]} - Cover')
        axes[1,i].hist(stego[:,:,i].flatten(), bins=256)
        axes[1,i].set_title(f'{labels[i]} - Stego')
    fig.suptitle('Histogram Comparison (Cover vs Stego)')
    plt.tight_layout(rect=[0,0,1,0.96])
    ensure_dir_exists(out_path)
    plt.savefig(out_path,dpi=150,bbox_inches='tight')
    plt.close(fig)

# --------------------------
# MAIN WORKFLOW
# --------------------------
def main():
    log("=== LSB + MLEA Steganography (Auto Message Safe) ===")
    log("Start time:", datetime.datetime.now().isoformat())

    if not os.path.exists(COVER_IMAGE_PATH):
        log(f"ERROR: Cover image not found at {COVER_IMAGE_PATH}")
        return

    try:
        cover=load_image_pil(COVER_IMAGE_PATH)
    except Exception as e:
        log("Failed to load cover image:", e)
        return

    if RESIZE_TO is not None:
        cover_pil=Image.fromarray(cover)
        cover_pil=cover_pil.resize(RESIZE_TO,resample=Image.LANCZOS)
        cover=np.array(cover_pil).astype(np.uint8)

    try:
        save_image_pil(cover, OUT_ORIGINAL_PNG)
    except: pass

    h,w,c=cover.shape
    if c!=3:
        log("Image must be RGB")
        return

    # ===== AUTOMATIC MESSAGE =====
    SECRET_MESSAGE = "This is a hidden message automatically embedded safely in the image."

    # Calculate max capacity in characters
    pixels = h * w
    total_capacity_bits = pixels * len(EMBED_CHANNEL_ORDER) * LSB_PER_CHANNEL
    max_payload_bits = total_capacity_bits - 32  # reserve 32 bits for length
    max_chars = max_payload_bits // 8

    if len(SECRET_MESSAGE) > max_chars:
        log(f"Message too long, truncating to {max_chars} characters")
        SECRET_MESSAGE = SECRET_MESSAGE[:max_chars]

    message_bytes = message_to_bytes(SECRET_MESSAGE)
    mle = MLEA() if USE_ENCRYPTION else None
    if USE_ENCRYPTION:
        encrypted = mle.encrypt(np.frombuffer(message_bytes,dtype=np.uint8))
        payload_bytes = bytes(encrypted.tolist())
    else:
        payload_bytes = message_bytes

    payload_len=len(payload_bytes)
    len_bits=format(payload_len,'032b')
    payload_bits=bytes_to_bitstring(payload_bytes)
    bitstream=len_bits+payload_bits

    try:
        stego=embed_lsb(cover,bitstream,EMBED_CHANNEL_ORDER,LSB_PER_CHANNEL)
    except Exception as e:
        log("Embedding failed:", e)
        return

    try:
        if OUT_STEGO.lower().endswith((".jpg",".jpeg")):
            cv2.imwrite(OUT_STEGO,cv2.cvtColor(stego,cv2.COLOR_RGB2BGR),[int(cv2.IMWRITE_JPEG_QUALITY),95])
        else:
            save_image_pil(stego, OUT_STEGO)
        log(f"Stego image saved as '{OUT_STEGO}'.")
    except Exception as e:
        log("Failed to save stego image:", e)
        return

    # Extract
    try:
        stego_loaded=load_image_pil(OUT_STEGO)
    except: stego_loaded=stego

    try:
        header_bits=extract_lsb(stego_loaded,EMBED_CHANNEL_ORDER,32,LSB_PER_CHANNEL)
        payload_len_extracted=int(header_bits,2)
        expected_payload_bits=payload_len_extracted*8
        total_expected_bits=32+expected_payload_bits
        extracted_all_bits=extract_lsb(stego_loaded,EMBED_CHANNEL_ORDER,total_expected_bits,LSB_PER_CHANNEL)
        extracted_payload_bits=extracted_all_bits[32:32+expected_payload_bits]
        extracted_payload_bytes=bitstring_to_bytes(extracted_payload_bits)
        if USE_ENCRYPTION:
            decrypted=mle.decrypt(np.frombuffer(extracted_payload_bytes,dtype=np.uint8))
            extracted_message=bytes_to_message(bytes(decrypted.tolist()))
        else:
            extracted_message=bytes_to_message(extracted_payload_bytes)
    except Exception as e:
        log("Extraction failed:", e)
        return

    save_text_file(OUT_EXTRACTED_TEXT,extracted_message)
    log(f"Extracted message saved to '{OUT_EXTRACTED_TEXT}'.")

    if extracted_message==SECRET_MESSAGE:
        log("✓ Message extraction verified.")
    else:
        log("⚠ Message mismatch detected.")

    metrics=calculate_metrics(cover,stego_loaded)
    log("\n=== Image Quality Metrics ===")
    log(f"PSNR: {metrics['PSNR']:.2f} dB")
    log(f"SSIM: {metrics['SSIM']}" if metrics.get("SSIM") is not None else "SSIM: (skimage not installed)")
    log(f"MSE: {metrics['MSE']:.6f}, RMSE: {metrics['RMSE']:.6f}, NCC: {metrics['NCC']:.6f}, MAE: {metrics['MAE']:.6f}")

    try:
        save_histogram_comparison(cover,stego_loaded,OUT_HIST)
        log(f"Histogram comparison saved as '{OUT_HIST}'.")
    except: pass

    log(f"\nDemo complete. Output stego file: {OUT_STEGO}")
    log("End time:", datetime.datetime.now().isoformat())

if __name__ == "__main__":
    main()
