import math
from PIL import Image
import sys


class BitStream:
    def __init__(self, data):
        self.data = data
        self.pos = 0        
        self.curr_byte = 0  
        self.bits_left = 0  
    
    def fill_buffer(self):
        if self.pos >= len(self.data):
            self.curr_byte = 0xFF 
            self.bits_left = 8
            return

        b = self.data[self.pos]
        self.pos += 1

        if b == 0xFF:
            if self.pos < len(self.data):
                nxt = self.data[self.pos]
                if nxt == 0x00:
                    self.pos += 1 
                elif nxt >= 0xD0 and nxt <= 0xD7:
                    pass 
        
        self.curr_byte = b
        self.bits_left = 8

    def read_bits(self, num_bits):
        value = 0
        for _ in range(num_bits):
            if self.bits_left == 0:
                self.fill_buffer()
            
            # Extract MSB
            bit = (self.curr_byte >> (self.bits_left - 1)) & 1
            value = (value << 1) | bit
            self.bits_left -= 1
            
        return value

class HuffmanDecoder:
    def __init__(self, huffman_table):
        self.huffman_table = huffman_table
        self.build_decode_table()
    
    def build_decode_table(self):
        bits = self.huffman_table['bits']
        symbols = self.huffman_table['symbols']
        self.mincode = [0] * 17
        self.maxcode = [-1] * 17
        self.valptr = [0] * 17
        
        sym_idx = 0
        code = 0
        for bit_len in range(1, 17):
            count = bits[bit_len - 1]
            if count > 0:
                self.mincode[bit_len] = code
                self.maxcode[bit_len] = code + count - 1
                self.valptr[bit_len] = sym_idx
                code = (code + count) << 1
                sym_idx += count
            else:
                self.maxcode[bit_len] = -1
                code = code << 1
                
        self.symbols = symbols
    
    def decode(self, bitstream):
        code = 0
        for bit_len in range(1, 17):
            bit = bitstream.read_bits(1)
            code = (code << 1) | bit
            
            if code <= self.maxcode[bit_len]:
                sym_idx = self.valptr[bit_len] + (code - self.mincode[bit_len])
                if sym_idx < len(self.symbols):
                    return self.symbols[sym_idx]
                return None
        return None


ZIGZAG_INDICES = [
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 57, 58, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    59, 60, 52, 45, 38, 31, 39, 46,
    53, 61, 62, 54, 47, 55, 56, 63
]

def decode_dc_value(symbol, bitstream):
    if symbol == 0: return 0
    magnitude = bitstream.read_bits(symbol)
    # Extend sign bit
    if magnitude < (1 << (symbol - 1)):
        magnitude = magnitude - (1 << symbol) + 1
    return magnitude

def decode_ac_value(symbol, bitstream):
    run_length = symbol >> 4
    magnitude_bits = symbol & 0x0F
    
    if magnitude_bits == 0: 
        if run_length == 15: # 0xF0 (ZRL)
            return (15, 0) 
        return (run_length, 0) # EOB (0x00)
        
    magnitude = bitstream.read_bits(magnitude_bits)
    if magnitude < (1 << (magnitude_bits - 1)):
        magnitude = magnitude - (1 << magnitude_bits) + 1
        
    return (run_length, magnitude)

def dequantize_zigzag(block, quant_table):
    if len(block) < 64: block += [0] * (64 - len(block))
    return [block[i] * quant_table[i] for i in range(64)]

def zigzag_to_raster(block):
    if len(block) < 64: block += [0] * (64 - len(block))
    raster = [0] * 64
    for i in range(64):
        raster[ZIGZAG_INDICES[i]] = block[i]
    return raster

COS_TABLE = [[math.cos((2 * x + 1) * u * math.pi / 16) for x in range(8)] for u in range(8)]
C_VALS = [1 / math.sqrt(2)] + [1] * 7

def inverse_DCT(block):
    result = [[0] * 8 for _ in range(8)]
    for x in range(8):
        for y in range(8):
            sum_val = 0.0
            for u in range(8):
                for v in range(8):
                    dct_val = block[u * 8 + v]
                    if dct_val == 0: continue
                    sum_val += C_VALS[u] * C_VALS[v] * dct_val * COS_TABLE[u][x] * COS_TABLE[v][y]
            result[x][y] = sum_val * 0.25
    return result

def clamp(val):
    return max(0, min(255, int(val + 0.5))) 

def ycbcr_to_rgb(y, cb, cr):
    r = y + 1.402 * (cr - 128)
    g = y - 0.34414 * (cb - 128) - 0.71414 * (cr - 128)
    b = y + 1.772 * (cb - 128)
    return (clamp(r), clamp(g), clamp(b))

def parse_segments(data):
    index = 0
    segments = []
    while index < len(data):
        if data[index] != 0xFF: 
            index += 1
            continue
            
        if index + 1 >= len(data): break
        marker = data[index:index+2]
        
        if marker == b'\xFF\xD8': # SOI
            index += 2
            continue 
        elif marker == b'\xFF\xD9': # EOI
            break 
        elif marker == b'\xFF\xDA': # SOS
            length = int.from_bytes(data[index+2:index+4], 'big')
            num_components = data[index+4]
            comps = []
            for i in range(num_components):
                off = index + 5 + (i * 2)
                comps.append({"id": data[off], "dc": data[off+1]>>4, "ac": data[off+1]&0x0F})
            segments.append({"type": "SOS", "components": comps})
            
            scan_start = index + 2 + length
            scan_data = data[scan_start:]
            if scan_data.endswith(b'\xFF\xD9'): 
                scan_data = scan_data[:-2]
            segments.append({"type": "SCAN_DATA", "data": scan_data})
            break 
        
        try:
            length = int.from_bytes(data[index+2:index+4], 'big')
            if marker == b'\xFF\xC0': # SOF0
                h = int.from_bytes(data[index+5:index+7], 'big')
                w = int.from_bytes(data[index+7:index+9], 'big')
                num = data[index+9]
                comps = []
                for i in range(num):
                    off = index + 10 + (i*3)
                    comps.append({"id": data[off], "h": data[off+1]>>4, "v": data[off+1]&0x0F, "qt": data[off+2]})
                segments.append({"type": "SOF0", "h": h, "w": w, "comps": comps})
            
            elif marker == b'\xFF\xDB': # DQT
                off = index + 4
                end = index + 2 + length
                while off < end:
                    qt_info = data[off]
                    qt_id = qt_info & 0x0F
                    precision = qt_info >> 4
                    if precision == 0:
                        vals = [data[off+1+i] for i in range(64)]
                        off += 65
                    else:
                        vals = []
                        for i in range(64):
                            val = (data[off+1 + i*2] << 8) + data[off+2 + i*2]
                            vals.append(val)
                        off += 129
                    segments.append({"type": "DQT", "id": qt_id, "vals": vals})
            
            elif marker == b'\xFF\xC4': # DHT
                off = index + 4
                end = index + 2 + length
                while off < end:
                    t_class = data[off] >> 4
                    t_id = data[off] & 0x0F
                    bits = [data[off+1+i] for i in range(16)]
                    count = sum(bits)
                    syms = [data[off+17+i] for i in range(count)]
                    segments.append({"type": "DHT", "class": t_class, "id": t_id, "bits": bits, "syms": syms})
                    off += 17 + count
            
            index += 2 + length
        except IndexError:
            break
    return segments


def extract_mcu_blocks(scan_data, sof0, dht_map, sos):
    bitstream = BitStream(scan_data)
    blocks = []
    
    dc_decs = [None]*4
    ac_decs = [None]*4

    comp_map = {c['id']: i for i,c in enumerate(sof0['comps'])}
    
    for s_comp in sos['components']:
        if s_comp['id'] in comp_map:
            idx = comp_map[s_comp['id']]
            if f"0_{s_comp['dc']}" in dht_map: dc_decs[idx] = HuffmanDecoder(dht_map[f"0_{s_comp['dc']}"])
            if f"1_{s_comp['ac']}" in dht_map: ac_decs[idx] = HuffmanDecoder(dht_map[f"1_{s_comp['ac']}"])

    h_samps = [c['h'] for c in sof0['comps']]
    v_samps = [c['v'] for c in sof0['comps']]
    max_h, max_v = max(h_samps), max(v_samps)
    mcu_w = (sof0['w'] + (max_h*8) - 1) // (max_h*8)
    mcu_h = (sof0['h'] + (max_v*8) - 1) // (max_v*8)
    
    dc_vals = [0]*4 
    
    print(f"Decoding {mcu_w}x{mcu_h} MCUs...")
    
    total_mcus = mcu_w * mcu_h
    for _ in range(total_mcus):
        for c_idx, comp in enumerate(sof0['comps']):
            for _ in range(h_samps[c_idx] * v_samps[c_idx]):
                block = [0]*64
                
                # DC Decoding
                if dc_decs[c_idx]:
                    sym = dc_decs[c_idx].decode(bitstream)
                    if sym is None: 
                        # Handle EOF gracefully if image is truncated
                        blocks.append(block)
                        continue
                        
                    diff = decode_dc_value(sym, bitstream)
                    dc_vals[c_idx] += diff
                    block[0] = dc_vals[c_idx]
                
                # AC Decoding
                if ac_decs[c_idx]:
                    k = 1
                    while k < 64:
                        sym = ac_decs[c_idx].decode(bitstream)
                        if sym == 0x00 or sym is None: # EOB
                            break
                        
                        run, val = decode_ac_value(sym, bitstream)
                        k += run
                        if k < 64:
                            block[k] = val
                            k += 1
                
                blocks.append(block)
                
    return blocks

def decode_jpeg(data):
    segs = parse_segments(data)
    sof0 = next(s for s in segs if s['type'] == 'SOF0')
    sos = next(s for s in segs if s['type'] == 'SOS')
    scan_data = next(s['data'] for s in segs if s['type'] == 'SCAN_DATA')
    
    dqt = {s['id']: s['vals'] for s in segs if s['type'] == 'DQT'}
    dht = {f"{s['class']}_{s['id']}": {'bits': s['bits'], 'symbols': s['syms']} for s in segs if s['type'] == 'DHT'}
    
    raw_blocks = extract_mcu_blocks(scan_data, sof0, dht, sos)
    print(f"Extracted {len(raw_blocks)} blocks")
    
    # Reconstruct Image
    h_samps = [c['h'] for c in sof0['comps']]
    v_samps = [c['v'] for c in sof0['comps']]
    max_h, max_v = max(h_samps), max(v_samps)
    mcu_w_px = max_h * 8
    mcu_h_px = max_v * 8
    
    mcu_cols = (sof0['w'] + mcu_w_px - 1) // mcu_w_px
    mcu_rows = (sof0['h'] + mcu_h_px - 1) // mcu_h_px
    
    img = [[[0,0,0] for _ in range(sof0['w'])] for _ in range(sof0['h'])]
    block_iter = iter(raw_blocks)
    
    for mcu_y in range(mcu_rows):
        for mcu_x in range(mcu_cols):
            mcu_buf = []
            
            for c_idx, comp in enumerate(sof0['comps']):
                c_buf = [[0]*(comp['h']*8) for _ in range(comp['v']*8)]
                q_table = dqt.get(comp['qt'], [1]*64)
                
                for br in range(comp['v']):
                    for bc in range(comp['h']):
                        block = next(block_iter)
                        
                        # Dequantize, Zigzag to Raster, Inverse DCT

                        deq = dequantize_zigzag(block, q_table)
                        raster = zigzag_to_raster(deq)
                        pixels = inverse_DCT(raster)
                        
                        for r in range(8):
                            for c in range(8):
                                c_buf[br*8+r][bc*8+c] = pixels[r][c] + 128
                mcu_buf.append(c_buf)
            
            base_x, base_y = mcu_x * mcu_w_px, mcu_y * mcu_h_px
            
            for y in range(mcu_h_px):
                for x in range(mcu_w_px):
                    if base_x+x >= sof0['w'] or base_y+y >= sof0['h']: continue
                    
                    if len(sof0['comps']) == 1:
                        # Grayscale
                        y_val = mcu_buf[0][(y*v_samps[0]*8)//mcu_h_px][(x*h_samps[0]*8)//mcu_w_px]
                        rgb = (clamp(y_val), clamp(y_val), clamp(y_val))
                    else:
                        # YCbCr
                        Y = mcu_buf[0][(y*v_samps[0]*8)//mcu_h_px][(x*h_samps[0]*8)//mcu_w_px]
                        Cb = mcu_buf[1][(y*v_samps[1]*8)//mcu_h_px][(x*h_samps[1]*8)//mcu_w_px]
                        Cr = mcu_buf[2][(y*v_samps[2]*8)//mcu_h_px][(x*h_samps[2]*8)//mcu_w_px]
                        rgb = ycbcr_to_rgb(Y, Cb, Cr)
                    
                    img[base_y+y][base_x+x] = rgb
                    
    return img, sof0['w'], sof0['h']

if __name__ == "__main__":

    filename = sys.argv[1]
    
    with open(filename, "rb") as f:
        data = f.read()
    
    print(f"Decoding {filename}...")
    img_data, w, h = decode_jpeg(data)
    
    pil_img = Image.new('RGB', (w, h))
    pixels = pil_img.load()
    for y in range(h):
        for x in range(w):
            pixels[x, y] = tuple(img_data[y][x])
    
    out_name = "decoded_" + filename.split('.')[0] + ".png"
    pil_img.save(out_name)
    print(f"Success! Saved {out_name}")
