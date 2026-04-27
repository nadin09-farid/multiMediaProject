import numpy as np
import heapq
from PIL import Image
from collections import Counter
import math


class HuffNode:
    def __init__(self, value=None, freq=0):
        self.value = value
        self.freq = freq
        self.left = None
        self.right = None

    def __lt__(self, other):
        return self.freq < other.freq


def create_tree(freq_dict):
    nodes = [HuffNode(val, f) for val, f in freq_dict.items()]
    heapq.heapify(nodes)

    while len(nodes) > 1:
        n1 = heapq.heappop(nodes)
        n2 = heapq.heappop(nodes)

        parent = HuffNode(None, n1.freq + n2.freq)
        parent.left = n1
        parent.right = n2

        heapq.heappush(nodes, parent)

    return nodes[0]


def assign_codes(node, code="", table=None):
    if table is None:
        table = {}

    if node is None:
        return table

    if node.value is not None:
        table[node.value] = code
        return table

    assign_codes(node.left, code + "0", table)
    assign_codes(node.right, code + "1", table)

    return table


def encode_image(path):
    image = Image.open(path).convert("L")
    pixel_array = np.array(image).flatten()

    freq = Counter(pixel_array)

    tree_root = create_tree(freq)
    code_table = assign_codes(tree_root)

    encoded_stream = "".join([code_table[p] for p in pixel_array])

    original_bits = len(pixel_array) * 8
    new_bits = len(encoded_stream)

    print("\n--- Encoding Done ---")
    print("Original Bits:", original_bits)
    print("Compressed Bits:", new_bits)
    print("Ratio:", round(original_bits / new_bits, 2))

    return encoded_stream, tree_root, image.size


def decode_image(bitstream, tree, size):
    result = []
    current = tree

    for b in bitstream:
        current = current.left if b == "0" else current.right

        if current.value is not None:
            result.append(current.value)
            current = tree

    img_arr = np.array(result, dtype=np.uint8)

    h, w = size[1], size[0]
    img_arr = img_arr.reshape(h, w)

    return Image.fromarray(img_arr)


def compute_mse(a, b):
    return np.mean((a - b) ** 2)

def compute_psnr(mse_val):
    if mse_val == 0:
        return 100
    return 20 * math.log10(255 / math.sqrt(mse_val))


file_name = r"C:\Users\Naden Farid\Downloads\kevin-oetiker-v17IhTzLICs-unsplash.jpg"
encoded_data, huff_tree, img_size = encode_image(file_name)

decoded_img = decode_image(encoded_data, huff_tree, img_size)
decoded_img.show()

orig = np.array(Image.open(file_name).convert("L"))
recon = np.array(decoded_img)

mse_val = compute_mse(orig, recon)
psnr_val = compute_psnr(mse_val)

print("\n--- Evaluation ---")
print("MSE:", mse_val)
print("PSNR:", psnr_val)