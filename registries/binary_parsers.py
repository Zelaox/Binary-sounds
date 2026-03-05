"""
Binary Parser Registry
Format-specific parsers for PE, ELF, Mach-O, PNG, MP4.
"""

import struct
from typing import Dict, Callable
from core.binary_parser_engine import BINARY_PARSERS


def pe_parser(data: bytes) -> dict:
    """
    Parse Windows PE/EXE format.
    
    Detects: MZ magic at offset 0, PE\\0\\0 at offset in DOS header.
    Extracts: COFF header, optional header, section table.
    
    Returns:
        dict: format_name, is_valid, header_info, sections, metadata
    """
    if len(data) < 64:
        raise ValueError("Data too short for PE header (minimum 64 bytes)")
    
    # Check MZ signature
    if data[0:2] != b'MZ':
        return {
            'format_name': 'pe',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    # Read DOS header to find PE offset
    pe_offset = struct.unpack('<I', data[60:64])[0]
    
    if len(data) < pe_offset + 4:
        return {
            'format_name': 'pe',
            'is_valid': False,
            'header_info': {'pe_offset': pe_offset},
            'sections': [],
            'metadata': {},
        }
    
    # Check PE signature
    if data[pe_offset:pe_offset+4] != b'PE\x00\x00':
        return {
            'format_name': 'pe',
            'is_valid': False,
            'header_info': {'pe_offset': pe_offset},
            'sections': [],
            'metadata': {},
        }
    
    # Parse COFF header (starts at pe_offset + 4)
    coff_start = pe_offset + 4
    if len(data) < coff_start + 20:
        raise ValueError("Data too short for COFF header")
    
    machine = struct.unpack('<H', data[coff_start:coff_start+2])[0]
    num_sections = struct.unpack('<H', data[coff_start+2:coff_start+4])[0]
    optional_header_size = struct.unpack('<H', data[coff_start+16:coff_start+18])[0]
    
    # Parse optional header for entry point and image base
    optional_start = coff_start + 20
    entry_point = 0
    image_base = 0
    
    if len(data) >= optional_start + optional_header_size:
        if optional_header_size >= 16:
            magic = struct.unpack('<H', data[optional_start:optional_start+2])[0]
            if magic == 0x10b:  # PE32
                if len(data) >= optional_start + 28:
                    entry_point = struct.unpack('<I', data[optional_start+16:optional_start+20])[0]
                    image_base = struct.unpack('<I', data[optional_start+28:optional_start+32])[0]
            elif magic == 0x20b:  # PE32+
                if len(data) >= optional_start + 24:
                    entry_point = struct.unpack('<I', data[optional_start+16:optional_start+20])[0]
                    image_base = struct.unpack('<Q', data[optional_start+24:optional_start+32])[0]
    
    # Parse section table
    section_start = optional_start + optional_header_size
    sections = []
    
    for i in range(num_sections):
        sec_offset = section_start + (i * 40)
        if len(data) < sec_offset + 40:
            break
        
        name_bytes = data[sec_offset:sec_offset+8]
        name = name_bytes.split(b'\x00')[0].decode('ascii', errors='ignore')
        virtual_size = struct.unpack('<I', data[sec_offset+8:sec_offset+12])[0]
        virtual_address = struct.unpack('<I', data[sec_offset+12:sec_offset+16])[0]
        raw_size = struct.unpack('<I', data[sec_offset+16:sec_offset+20])[0]
        raw_address = struct.unpack('<I', data[sec_offset+20:sec_offset+24])[0]
        
        # Map section name to type
        section_type = 'unknown'
        name_lower = name.lower()
        if name_lower in ('.text', '.code'):
            section_type = 'code'
        elif name_lower in ('.data', '.rdata', '.idata', '.edata'):
            section_type = 'data'
        elif name_lower == '.bss':
            section_type = 'bss'
        elif name_lower in ('.rsrc', '.reloc'):
            section_type = 'metadata'
        
        sections.append({
            'name': name,
            'offset': raw_address,
            'size': raw_size,
            'type': section_type,
            'virtual_address': virtual_address,
            'virtual_size': virtual_size,
        })
    
    return {
        'format_name': 'pe',
        'is_valid': True,
        'header_info': {
            'pe_offset': pe_offset,
            'machine': machine,
            'num_sections': num_sections,
        },
        'sections': sections,
        'metadata': {
            'entry_point': entry_point,
            'image_base': image_base,
            'architecture': '32-bit' if machine == 0x14c else '64-bit' if machine == 0x8664 else 'unknown',
        },
    }


def elf_parser(data: bytes) -> dict:
    """
    Parse Linux/Unix ELF format.
    
    Detects: \\x7fELF magic at offset 0.
    Extracts: ELF header, program headers, section headers.
    """
    if len(data) < 16:
        raise ValueError("Data too short for ELF header (minimum 16 bytes)")
    
    # Check ELF magic
    if data[0:4] != b'\x7fELF':
        return {
            'format_name': 'elf',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    ei_class = data[4]  # 1 = 32-bit, 2 = 64-bit
    ei_data = data[5]   # 1 = little-endian, 2 = big-endian
    
    if ei_class not in (1, 2) or ei_data not in (1, 2):
        return {
            'format_name': 'elf',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    endian = '<' if ei_data == 1 else '>'
    is_64bit = ei_class == 2
    
    # Parse ELF header
    if is_64bit:
        if len(data) < 64:
            raise ValueError("Data too short for 64-bit ELF header")
        e_type = struct.unpack(endian + 'H', data[16:18])[0]
        e_machine = struct.unpack(endian + 'H', data[18:20])[0]
        e_entry = struct.unpack(endian + 'Q', data[24:32])[0]
        e_phoff = struct.unpack(endian + 'Q', data[32:40])[0]
        e_shoff = struct.unpack(endian + 'Q', data[40:48])[0]
        e_shnum = struct.unpack(endian + 'H', data[60:62])[0]
    else:
        if len(data) < 52:
            raise ValueError("Data too short for 32-bit ELF header")
        e_type = struct.unpack(endian + 'H', data[16:18])[0]
        e_machine = struct.unpack(endian + 'H', data[18:20])[0]
        e_entry = struct.unpack(endian + 'I', data[24:28])[0]
        e_phoff = struct.unpack(endian + 'I', data[28:32])[0]
        e_shoff = struct.unpack(endian + 'I', data[32:36])[0]
        e_shnum = struct.unpack(endian + 'H', data[48:50])[0]
    
    sections = []
    # Try to parse section headers
    if e_shoff > 0 and e_shnum > 0:
        sh_size = 64 if is_64bit else 40
        for i in range(min(e_shnum, 100)):  # Limit to 100 sections
            sh_offset = e_shoff + (i * sh_size)
            if len(data) < sh_offset + sh_size:
                break
            
            # Parse section header
            if is_64bit:
                sh_name_off = struct.unpack(endian + 'I', data[sh_offset:sh_offset+4])[0]
                sh_type = struct.unpack(endian + 'I', data[sh_offset+4:sh_offset+8])[0]
                sh_flags = struct.unpack(endian + 'Q', data[sh_offset+8:sh_offset+16])[0]
                sh_addr = struct.unpack(endian + 'Q', data[sh_offset+16:sh_offset+24])[0]
                sh_offset_val = struct.unpack(endian + 'Q', data[sh_offset+24:sh_offset+32])[0]
                sh_size_val = struct.unpack(endian + 'Q', data[sh_offset+32:sh_offset+40])[0]
            else:
                sh_name_off = struct.unpack(endian + 'I', data[sh_offset:sh_offset+4])[0]
                sh_type = struct.unpack(endian + 'I', data[sh_offset+4:sh_offset+8])[0]
                sh_flags = struct.unpack(endian + 'I', data[sh_offset+8:sh_offset+12])[0]
                sh_addr = struct.unpack(endian + 'I', data[sh_offset+12:sh_offset+16])[0]
                sh_offset_val = struct.unpack(endian + 'I', data[sh_offset+16:sh_offset+20])[0]
                sh_size_val = struct.unpack(endian + 'I', data[sh_offset+20:sh_offset+24])[0]
            
            # Map section type and flags to category
            section_type = 'unknown'
            # SHT_PROGBITS = 1, SHT_NOBITS = 8
            if sh_type == 1:  # SHT_PROGBITS
                if sh_flags & 0x4:  # SHF_EXECINSTR
                    section_type = 'code'
                else:
                    section_type = 'data'
            elif sh_type == 8:  # SHT_NOBITS
                section_type = 'bss'
            elif sh_type == 2:  # SHT_SYMTAB or SHT_DYNSYM
                section_type = 'metadata'
            
            sections.append({
                'name': f'section_{i}',
                'offset': sh_offset_val,
                'size': sh_size_val,
                'type': section_type,
                'index': i,
            })
    
    return {
        'format_name': 'elf',
        'is_valid': True,
        'header_info': {
            'type': e_type,
            'machine': e_machine,
        },
        'sections': sections,
        'metadata': {
            'entry_point': e_entry,
            'architecture': '64-bit' if is_64bit else '32-bit',
            'endianness': 'little' if ei_data == 1 else 'big',
        },
    }


def mach_o_parser(data: bytes) -> dict:
    """
    Parse macOS Mach-O format.
    
    Detects: FEEDFACE (32-bit), FEEDFACF (64-bit), or CFFAEDFE (fat).
    """
    if len(data) < 4:
        raise ValueError("Data too short for Mach-O header (minimum 4 bytes)")
    
    magic = struct.unpack('>I', data[0:4])[0]
    
    is_valid = False
    is_64bit = False
    is_fat = False
    
    if magic == 0xFEEDFACE:
        is_valid = True
        is_64bit = False
    elif magic == 0xFEEDFACF:
        is_valid = True
        is_64bit = True
    elif magic == 0xCAFEBABE or magic == 0xCAFEBABE:  # Fat binary (big-endian)
        is_valid = True
        is_fat = True
    elif magic == 0xCFFAEDFE:  # Fat binary (little-endian)
        is_valid = True
        is_fat = True
    
    if not is_valid:
        return {
            'format_name': 'mach_o',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    sections = []
    entry_point = 0
    
    if is_fat:
        # Fat binary - simplified parsing
        if len(data) >= 8:
            nfat_arch = struct.unpack('>I', data[4:8])[0]
            sections.append({'name': '__FAT', 'type': 'fat_header'})
    else:
        # Regular Mach-O
        if len(data) >= 32:
            cputype = struct.unpack('<I', data[4:8])[0]
            cpusubtype = struct.unpack('<I', data[8:12])[0]
            filetype = struct.unpack('<I', data[12:16])[0]
            ncmds = struct.unpack('<I', data[16:20])[0]
            sizeofcmds = struct.unpack('<I', data[20:24])[0]
            
            # Try to parse load commands (simplified)
            sections.append({'name': '__TEXT', 'type': 'segment'})
            sections.append({'name': '__DATA', 'type': 'segment'})
    
    return {
        'format_name': 'mach_o',
        'is_valid': True,
        'header_info': {
            'magic': hex(magic),
            'is_fat': is_fat,
        },
        'sections': sections,
        'metadata': {
            'entry_point': entry_point,
            'architecture': '64-bit' if is_64bit else '32-bit',
        },
    }


def png_parser(data: bytes) -> dict:
    """
    Parse PNG format.
    
    Detects: \\x89PNG\\r\\n\\x1a\\n magic.
    Extracts: IHDR, chunks.
    """
    if len(data) < 8:
        raise ValueError("Data too short for PNG header (minimum 8 bytes)")
    
    # Check PNG signature
    if data[0:8] != b'\x89PNG\r\n\x1a\n':
        return {
            'format_name': 'png',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    chunks = []
    offset = 8
    
    # Parse chunks
    while offset < len(data) - 8:
        if len(data) < offset + 8:
            break
        
        chunk_length = struct.unpack('>I', data[offset:offset+4])[0]
        chunk_type = data[offset+4:offset+8]
        
        if len(data) < offset + 12 + chunk_length:
            break
        
        chunk_name = chunk_type.decode('ascii', errors='ignore')
        
        # Map chunk type to section type
        section_type = 'metadata'
        if chunk_name == 'IHDR' or chunk_name == 'IEND':
            section_type = 'header'
        elif chunk_name == 'IDAT':
            section_type = 'data'
        
        chunks.append({
            'name': chunk_name,
            'offset': offset,
            'size': chunk_length + 12,  # Include chunk header and CRC
            'type': section_type,
            'length': chunk_length,
        })
        
        offset += 12 + chunk_length
        
        # Stop at IEND
        if chunk_type == b'IEND':
            break
    
    # Parse IHDR if present
    width = 0
    height = 0
    color_type = 0
    bit_depth = 0
    
    if chunks and chunks[0]['name'] == 'IHDR':
        ihdr_offset = chunks[0]['offset'] + 8
        if len(data) >= ihdr_offset + 13:
            width = struct.unpack('>I', data[ihdr_offset:ihdr_offset+4])[0]
            height = struct.unpack('>I', data[ihdr_offset+4:ihdr_offset+8])[0]
            bit_depth = data[ihdr_offset+8]
            color_type = data[ihdr_offset+9]
    
    return {
        'format_name': 'png',
        'is_valid': True,
        'header_info': {
            'chunks': [c['name'] for c in chunks],
        },
        'sections': chunks,
        'metadata': {
            'width': width,
            'height': height,
            'color_type': color_type,
            'bit_depth': bit_depth,
        },
    }


def mp4_parser(data: bytes) -> dict:
    """
    Parse MP4 format.
    
    Detects: ftyp box at start (after potential leading bytes).
    Extracts: box structure (moov, mdat, etc.).
    """
    if len(data) < 8:
        raise ValueError("Data too short for MP4 header (minimum 8 bytes)")
    
    # Look for ftyp box (can be at offset 0 or after some leading bytes)
    ftyp_offset = -1
    for i in range(min(32, len(data) - 8)):
        if data[i:i+4] == b'ftyp':
            ftyp_offset = i
            break
    
    if ftyp_offset < 0:
        return {
            'format_name': 'mp4',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    # Parse ftyp box
    if len(data) < ftyp_offset + 8:
        return {
            'format_name': 'mp4',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    box_size = struct.unpack('>I', data[ftyp_offset-4:ftyp_offset])[0] if ftyp_offset >= 4 else 0
    major_brand = data[ftyp_offset+4:ftyp_offset+8].decode('ascii', errors='ignore')
    
    # Parse compatible brands
    compatible_brands = []
    if box_size > 8:
        brands_start = ftyp_offset + 8
        brands_end = ftyp_offset + box_size
        for i in range(brands_start, min(brands_end, len(data)) - 3, 4):
            brand = data[i:i+4].decode('ascii', errors='ignore')
            compatible_brands.append(brand)
    
    # Find other boxes (simplified)
    boxes = []
    offset = ftyp_offset + box_size if box_size > 0 else ftyp_offset + 8
    
    while offset < len(data) - 8:
        if len(data) < offset + 8:
            break
        
        box_size_val = struct.unpack('>I', data[offset:offset+4])[0]
        box_type = data[offset+4:offset+8].decode('ascii', errors='ignore')
        
        if box_size_val == 0 or box_size_val > len(data) - offset:
            break
        
        # Map box type to section type
        section_type = 'metadata'
        if box_type in ('ftyp', 'moov'):
            section_type = 'header'
        elif box_type == 'mdat':
            section_type = 'data'
        
        boxes.append({
            'name': box_type,
            'offset': offset,
            'size': box_size_val,
            'type': section_type,
        })
        
        offset += box_size_val
        
        # Limit to first 20 boxes
        if len(boxes) >= 20:
            break
    
    return {
        'format_name': 'mp4',
        'is_valid': True,
        'header_info': {
            'major_brand': major_brand,
            'compatible_brands': compatible_brands,
        },
        'sections': boxes,
        'metadata': {},
    }


def jpeg_parser(data: bytes) -> dict:
    """
    Parse JPEG format.
    
    Detects: \\xff\\xd8\\xff magic at offset 0.
    Extracts: JFIF/EXIF markers, dimensions from SOF marker.
    """
    if len(data) < 3:
        raise ValueError("Data too short for JPEG header (minimum 3 bytes)")
    
    # Check JPEG magic bytes
    if data[0:3] != b'\xff\xd8\xff':
        return {
            'format_name': 'jpeg',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    # Scan for markers
    has_jfif = False
    has_exif = False
    markers = []
    width = 0
    height = 0
    color_components = 0
    bits_per_sample = 0
    sections = []
    header_end = 2
    
    offset = 2  # Start after SOI marker
    while offset < len(data) - 1:
        if data[offset] != 0xff:
            offset += 1
            continue
        
        marker = data[offset + 1] if offset + 1 < len(data) else 0
        
        # Skip padding bytes (0xff followed by 0x00)
        if marker == 0x00:
            offset += 2
            continue
        
        # Check for JFIF marker (APP0)
        if marker == 0xe0:
            has_jfif = True
            markers.append('APP0')
            if offset + 4 < len(data) and data[offset + 4:offset + 9] == b'JFIF\x00':
                has_jfif = True
            if offset + 4 < len(data):
                segment_length = struct.unpack('>H', data[offset + 2:offset + 4])[0]
                sections.append({
                    'name': 'JFIF',
                    'offset': offset,
                    'size': 2 + segment_length,
                    'type': 'metadata',
                })
        
        # Check for EXIF marker (APP1)
        if marker == 0xe1:
            has_exif = True
            markers.append('APP1')
            if offset + 4 < len(data):
                segment_length = struct.unpack('>H', data[offset + 2:offset + 4])[0]
                sections.append({
                    'name': 'EXIF',
                    'offset': offset,
                    'size': 2 + segment_length,
                    'type': 'metadata',
                })
        
        # Start of Frame markers (SOF0-SOF15) contain image dimensions
        if 0xc0 <= marker <= 0xcf and marker != 0xc4 and marker != 0xc8:
            if offset + 7 < len(data):
                # SOF marker structure: marker (2 bytes) + length (2 bytes) + precision (1 byte) + height (2 bytes) + width (2 bytes)
                length = struct.unpack('>H', data[offset + 2:offset + 4])[0]
                if offset + 7 < len(data):
                    bits_per_sample = data[offset + 4]
                    height = struct.unpack('>H', data[offset + 5:offset + 7])[0]
                    if offset + 9 < len(data):
                        width = struct.unpack('>H', data[offset + 7:offset + 9])[0]
                        if offset + 10 < len(data):
                            color_components = data[offset + 9]
                header_end = offset + 2 + length
                # Add header section
                sections.insert(0, {
                    'name': 'JPEG Header',
                    'offset': 0,
                    'size': header_end,
                    'type': 'header',
                })
                # Image data section (from SOF to EOI)
                eoi_offset = data.rfind(b'\xff\xd9')
                if eoi_offset > header_end:
                    sections.append({
                        'name': 'Image Data',
                        'offset': header_end,
                        'size': eoi_offset - header_end + 2,
                        'type': 'data',
                    })
                break  # Found dimensions, can stop
        
        # Skip marker segment
        if 0xe0 <= marker <= 0xef:  # APP markers
            if offset + 4 < len(data):
                segment_length = struct.unpack('>H', data[offset + 2:offset + 4])[0]
                offset += 2 + segment_length
            else:
                offset += 2
        else:
            offset += 2
    
    return {
        'format_name': 'jpeg',
        'is_valid': True,
        'header_info': {
            'jfif': has_jfif,
            'exif': has_exif,
            'markers': markers,
        },
        'sections': sections,
        'metadata': {
            'width': width,
            'height': height,
            'color_components': color_components,
            'bits_per_sample': bits_per_sample,
        },
    }


def gif_parser(data: bytes) -> dict:
    """
    Parse GIF format.
    
    Detects: GIF87a or GIF89a magic at offset 0.
    Extracts: Header info, detects animation.
    """
    if len(data) < 6:
        raise ValueError("Data too short for GIF header (minimum 6 bytes)")
    
    # Check GIF signature
    if data[0:3] != b'GIF':
        return {
            'format_name': 'gif',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    version = data[3:6].decode('ascii', errors='ignore')
    if version not in ('87a', '89a'):
        return {
            'format_name': 'gif',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    if len(data) < 13:
        return {
            'format_name': 'gif',
            'is_valid': False,
            'header_info': {'version': version},
            'sections': [],
            'metadata': {},
        }
    
    # Parse logical screen descriptor
    width = struct.unpack('<H', data[6:8])[0]
    height = struct.unpack('<H', data[8:10])[0]
    packed = data[10]
    has_color_table = (packed & 0x80) != 0
    color_resolution = ((packed >> 4) & 0x07) + 1
    global_color_table_size = 2 << (packed & 0x07)
    
    # Check for animation (GIF89a with multiple image descriptors)
    is_animated = False
    num_frames = 1  # At least one frame
    offset = 13
    
    # Add header section
    header_size = 13
    if has_color_table:
        header_size += global_color_table_size * 3
    sections.append({
        'name': 'GIF Header',
        'offset': 0,
        'size': header_size,
        'type': 'header',
    })
    
    # Skip global color table if present
    if has_color_table:
        offset += global_color_table_size * 3
    
    # Count image descriptors to detect animation
    image_start = offset
    while offset < len(data) - 1:
        if data[offset] == 0x2c:  # Image separator
            num_frames += 1
            is_animated = num_frames > 1
            # Skip image descriptor (10 bytes) + local color table if present
            if offset + 10 < len(data):
                local_packed = data[offset + 9]
                has_local_color_table = (local_packed & 0x80) != 0
                if has_local_color_table:
                    local_size = 2 << (local_packed & 0x07)
                    offset += 10 + (local_size * 3)
                else:
                    offset += 10
            else:
                offset += 10
        elif data[offset] == 0x21:  # Extension introducer
            if offset + 2 < len(data):
                ext_type = data[offset + 1]
                if ext_type == 0xf9:  # Graphic control extension
                    if offset + 8 < len(data):
                        block_size = data[offset + 2]
                        offset += 3 + block_size + 1  # Skip extension + terminator
                    else:
                        offset += 2
                elif ext_type == 0xff:  # Application extension (animation)
                    if offset + 14 < len(data):
                        block_size = data[offset + 2]
                        if data[offset + 3:offset + 11] == b'NETSCAPE':
                            is_animated = True
                        offset += 3 + block_size + 1
                    else:
                        offset += 2
                else:
                    offset += 2
            else:
                offset += 1
        elif data[offset] == 0x3b:  # Trailer
            # Add image data section
            if image_start < offset:
                sections.append({
                    'name': 'Image Data',
                    'offset': image_start,
                    'size': offset - image_start + 1,
                    'type': 'data',
                })
            break
        else:
            offset += 1
        
        # Safety limit
        if offset > len(data) or num_frames > 1000:
            break
    
    return {
        'format_name': 'gif',
        'is_valid': True,
        'header_info': {
            'version': version,
            'width': width,
            'height': height,
            'has_color_table': has_color_table,
        },
        'sections': sections,
        'metadata': {
            'is_animated': is_animated,
            'num_frames': num_frames,
            'color_resolution': color_resolution,
        },
    }


def zip_parser(data: bytes) -> dict:
    """
    Parse ZIP format.
    
    Detects: PK\\x03\\x04 (local file header) or PK\\x05\\x06 (end of central directory).
    Extracts: File entries, compression methods.
    """
    if len(data) < 4:
        raise ValueError("Data too short for ZIP header (minimum 4 bytes)")
    
    # Check for ZIP signature (local file header or end of central directory)
    has_local_header = data[0:4] == b'PK\x03\x04'
    has_end_record = False
    end_record_offset = -1
    
    # Look for end of central directory record (last 65557 bytes)
    search_start = max(0, len(data) - 65557)
    for i in range(search_start, len(data) - 3):
        if data[i:i+4] == b'PK\x05\x06':
            has_end_record = True
            end_record_offset = i
            break
    
    if not has_local_header and not has_end_record:
        return {
            'format_name': 'zip',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    num_files = 0
    compression_methods = []
    file_entries = []
    comment = ''
    is_encrypted = False
    
    if has_end_record and end_record_offset >= 0:
        # Parse end of central directory record
        if len(data) >= end_record_offset + 22:
            num_files = struct.unpack('<H', data[end_record_offset + 10:end_record_offset + 12])[0]
            central_dir_offset = struct.unpack('<I', data[end_record_offset + 16:end_record_offset + 20])[0]
            comment_length = struct.unpack('<H', data[end_record_offset + 20:end_record_offset + 22])[0]
            
            if comment_length > 0 and end_record_offset + 22 + comment_length <= len(data):
                comment = data[end_record_offset + 22:end_record_offset + 22 + comment_length].decode('utf-8', errors='ignore')
            
            # Parse central directory entries
            offset = central_dir_offset
            for i in range(min(num_files, 1000)):  # Limit to 1000 files
                if offset + 46 > len(data):
                    break
                
                if data[offset:offset+4] != b'PK\x01\x02':
                    break
                
                # Parse central directory file header
                compression_method = struct.unpack('<H', data[offset + 10:offset + 12])[0]
                if compression_method not in compression_methods:
                    compression_methods.append(compression_method)
                
                flags = struct.unpack('<H', data[offset + 6:offset + 8])[0]
                if flags & 0x01:  # Encrypted
                    is_encrypted = True
                
                filename_length = struct.unpack('<H', data[offset + 28:offset + 30])[0]
                extra_field_length = struct.unpack('<H', data[offset + 30:offset + 32])[0]
                comment_length_entry = struct.unpack('<H', data[offset + 32:offset + 34])[0]
                
                filename = ''
                if filename_length > 0 and offset + 46 + filename_length <= len(data):
                    filename = data[offset + 46:offset + 46 + filename_length].decode('utf-8', errors='ignore')
                
                # Get local file header offset
                local_header_offset = struct.unpack('<I', data[offset + 42:offset + 46])[0]
                compressed_size = struct.unpack('<I', data[offset + 20:offset + 24])[0]
                
                file_entries.append({
                    'name': filename,
                    'offset': local_header_offset,
                    'size': compressed_size,
                    'type': 'archive_entry',
                    'compression_method': compression_method,
                })
                
                offset += 46 + filename_length + extra_field_length + comment_length_entry
    
    return {
        'format_name': 'zip',
        'is_valid': True,
        'header_info': {
            'num_files': num_files,
            'compression_methods': compression_methods,
        },
        'sections': file_entries,
        'metadata': {
            'comment': comment,
            'is_encrypted': is_encrypted,
        },
    }


def pdf_parser(data: bytes) -> dict:
    """
    Parse PDF format.
    
    Detects: %PDF- magic at offset 0.
    Extracts: Version, xref table, object count.
    """
    if len(data) < 5:
        raise ValueError("Data too short for PDF header (minimum 5 bytes)")
    
    # Check PDF signature
    if data[0:4] != b'%PDF':
        return {
            'format_name': 'pdf',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    # Parse version (e.g., "%PDF-1.4")
    version = '1.0'
    if len(data) >= 8:
        version_str = data[5:8].decode('ascii', errors='ignore')
        if version_str.startswith('1.'):
            version = version_str
    
    # Find xref table (cross-reference table)
    xref_offset = -1
    num_objects = 0
    is_encrypted = False
    has_metadata = False
    sections = []
    
    # Add PDF header section
    header_end = 8
    sections.append({
        'name': 'PDF Header',
        'offset': 0,
        'size': header_end,
        'type': 'header',
    })
    
    # Search backwards from end for "xref" keyword
    search_start = max(0, len(data) - 2048)  # Last 2KB
    for i in range(len(data) - 4, search_start - 1, -1):
        if data[i:i+4] == b'xref':
            xref_offset = i
            # Try to parse xref entry count
            if i + 20 < len(data):
                # Look for "trailer" after xref
                trailer_pos = data.find(b'trailer', i)
                if trailer_pos > i:
                    # Try to find object count in trailer
                    obj_keyword = data.find(b'/Size', trailer_pos)
                    if obj_keyword > 0 and obj_keyword < len(data) - 20:
                        # Extract number after /Size
                        size_start = obj_keyword + 5
                        size_end = size_start
                        while size_end < len(data) and data[size_end] in b' \t\n\r':
                            size_end += 1
                        num_start = size_end
                        num_end = num_start
                        while num_end < len(data) and data[num_end] in b'0123456789':
                            num_end += 1
                        if num_end > num_start:
                            try:
                                num_objects = int(data[num_start:num_end].decode('ascii'))
                            except ValueError:
                                pass
            break
    
    # Check for encryption (look for /Encrypt in trailer)
    if xref_offset > 0:
        trailer_pos = data.find(b'trailer', xref_offset)
        if trailer_pos > 0:
            encrypt_pos = data.find(b'/Encrypt', trailer_pos)
            if encrypt_pos > 0:
                is_encrypted = True
            
            # Check for metadata
            metadata_pos = data.find(b'/Metadata', trailer_pos)
            if metadata_pos > 0:
                has_metadata = True
                
            # Add trailer section
            if trailer_pos > 0:
                sections.append({
                    'name': 'Trailer',
                    'offset': trailer_pos,
                    'size': len(data) - trailer_pos,
                    'type': 'header',
                })
    
    return {
        'format_name': 'pdf',
        'is_valid': True,
        'header_info': {
            'version': version,
            'xref_offset': xref_offset,
        },
        'sections': sections,
        'metadata': {
            'num_objects': num_objects,
            'is_encrypted': is_encrypted,
            'has_metadata': has_metadata,
        },
    }


def wav_parser(data: bytes) -> dict:
    """
    Parse WAV format.
    
    Detects: RIFF at offset 0, WAVE at offset 8.
    Extracts: Audio format information.
    """
    if len(data) < 12:
        raise ValueError("Data too short for WAV header (minimum 12 bytes)")
    
    # Check RIFF signature
    if data[0:4] != b'RIFF':
        return {
            'format_name': 'wav',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    # Check WAVE signature
    if data[8:12] != b'WAVE':
        return {
            'format_name': 'wav',
            'is_valid': False,
            'header_info': {'chunk_size': struct.unpack('<I', data[4:8])[0]},
            'sections': [],
            'metadata': {},
        }
    
    chunk_size = struct.unpack('<I', data[4:8])[0]
    chunks = []
    sections = []
    sample_rate = 0
    channels = 0
    bits_per_sample = 0
    duration_estimate = 0.0
    
    # Add RIFF header section
    sections.append({
        'name': 'RIFF Header',
        'offset': 0,
        'size': 12,
        'type': 'header',
    })
    
    # Parse chunks
    offset = 12
    while offset < len(data) - 8:
        if offset + 8 > len(data):
            break
        
        chunk_id = data[offset:offset+4]
        chunk_size_chunk = struct.unpack('<I', data[offset+4:offset+8])[0]
        
        if chunk_size_chunk > len(data) - offset - 8:
            break
        
        chunk_name = chunk_id.decode('ascii', errors='ignore')
        chunks.append({
            'name': chunk_name,
            'offset': offset,
            'length': chunk_size_chunk,
        })
        
        # Map chunk type to section type
        section_type = 'metadata'
        if chunk_id == b'fmt ':
            section_type = 'header'
        elif chunk_id == b'data':
            section_type = 'data'
        
        sections.append({
            'name': chunk_name,
            'offset': offset,
            'size': 8 + chunk_size_chunk,
            'type': section_type,
        })
        
        # Parse fmt chunk
        if chunk_id == b'fmt ':
            if offset + 20 < len(data):
                audio_format = struct.unpack('<H', data[offset + 8:offset + 10])[0]
                channels = struct.unpack('<H', data[offset + 10:offset + 12])[0]
                sample_rate = struct.unpack('<I', data[offset + 12:offset + 16])[0]
                bits_per_sample = struct.unpack('<H', data[offset + 22:offset + 24])[0]
        
        # Parse data chunk for duration estimate
        if chunk_id == b'data':
            if sample_rate > 0 and channels > 0 and bits_per_sample > 0:
                bytes_per_sample = bits_per_sample // 8
                frame_size = channels * bytes_per_sample
                if frame_size > 0:
                    num_samples = chunk_size_chunk // frame_size
                    duration_estimate = num_samples / sample_rate
        
        offset += 8 + chunk_size_chunk
        
        # Limit to first 50 chunks
        if len(chunks) >= 50:
            break
    
    return {
        'format_name': 'wav',
        'is_valid': True,
        'header_info': {
            'chunk_size': chunk_size,
            'format': 'PCM' if chunks else 'unknown',
        },
        'sections': sections,
        'metadata': {
            'sample_rate': sample_rate,
            'channels': channels,
            'bits_per_sample': bits_per_sample,
            'duration_estimate': duration_estimate,
        },
    }


def tiff_parser(data: bytes) -> dict:
    """
    Parse TIFF format.
    
    Detects: II\\x2a\\x00 (little-endian) or MM\\x00\\x2a (big-endian) at offset 0.
    Extracts: Image dimensions, compression info.
    """
    if len(data) < 8:
        raise ValueError("Data too short for TIFF header (minimum 8 bytes)")
    
    # Check TIFF magic bytes
    is_little_endian = data[0:4] == b'II\x2a\x00'
    is_big_endian = data[0:4] == b'MM\x00\x2a'
    
    if not is_little_endian and not is_big_endian:
        return {
            'format_name': 'tiff',
            'is_valid': False,
            'header_info': {},
            'sections': [],
            'metadata': {},
        }
    
    endian = '<' if is_little_endian else '>'
    endianness = 'little' if is_little_endian else 'big'
    
    # Add TIFF header section
    sections = [{
        'name': 'TIFF Header',
        'offset': 0,
        'size': 8,
        'type': 'header',
    }]
    
    # Read IFD offset
    ifd_offset = struct.unpack(endian + 'I', data[4:8])[0]
    
    if ifd_offset == 0 or ifd_offset >= len(data):
        return {
            'format_name': 'tiff',
            'is_valid': True,
            'header_info': {
                'endianness': endianness,
                'ifd_offset': ifd_offset,
            },
            'sections': sections,
            'metadata': {},
        }
    
    # Parse first IFD entry
    width = 0
    height = 0
    bits_per_sample = 8
    compression = 'none'
    photometric = 'unknown'
    
    if ifd_offset + 2 < len(data):
        num_entries = struct.unpack(endian + 'H', data[ifd_offset:ifd_offset+2])[0]
        
        # Parse IFD entries (limit to first 20)
        for i in range(min(num_entries, 20)):
            entry_offset = ifd_offset + 2 + (i * 12)
            if entry_offset + 12 > len(data):
                break
            
            tag = struct.unpack(endian + 'H', data[entry_offset:entry_offset+2])[0]
            tag_type = struct.unpack(endian + 'H', data[entry_offset+2:entry_offset+4])[0]
            count = struct.unpack(endian + 'I', data[entry_offset+4:entry_offset+8])[0]
            value_offset = struct.unpack(endian + 'I', data[entry_offset+8:entry_offset+12])[0]
            
            # Tag 256 = ImageWidth
            if tag == 256:
                if tag_type == 3:  # SHORT
                    width = value_offset & 0xFFFF
                elif tag_type == 4:  # LONG
                    width = value_offset
            
            # Tag 257 = ImageLength (height)
            if tag == 257:
                if tag_type == 3:  # SHORT
                    height = value_offset & 0xFFFF
                elif tag_type == 4:  # LONG
                    height = value_offset
            
            # Tag 258 = BitsPerSample
            if tag == 258:
                if tag_type == 3:  # SHORT
                    bits_per_sample = value_offset & 0xFFFF
                elif value_offset < len(data) and tag_type == 3:
                    bits_per_sample = struct.unpack(endian + 'H', data[value_offset:value_offset+2])[0]
            
            # Tag 259 = Compression
            if tag == 259:
                if tag_type == 3:  # SHORT
                    comp_val = value_offset & 0xFFFF
                    compression_map = {
                        1: 'none',
                        2: 'ccitt',
                        3: 'group3',
                        4: 'group4',
                        5: 'lzw',
                        6: 'jpeg',
                        7: 'packbits',
                        8: 'deflate',
                    }
                    compression = compression_map.get(comp_val, f'unknown_{comp_val}')
            
            # Tag 262 = PhotometricInterpretation
            if tag == 262:
                if tag_type == 3:  # SHORT
                    photo_val = value_offset & 0xFFFF
                    photo_map = {
                        0: 'white_is_zero',
                        1: 'black_is_zero',
                        2: 'rgb',
                        3: 'palette',
                        4: 'transparency_mask',
                    }
                    photometric = photo_map.get(photo_val, f'unknown_{photo_val}')
    
    # Add IFD section
    if ifd_offset > 0 and ifd_offset < len(data):
        sections.append({
            'name': 'IFD',
            'offset': ifd_offset,
            'size': min(1000, len(data) - ifd_offset),  # Approximate
            'type': 'metadata',
        })
    
    return {
        'format_name': 'tiff',
        'is_valid': True,
        'header_info': {
            'endianness': endianness,
            'ifd_offset': ifd_offset,
        },
        'sections': sections,
        'metadata': {
            'width': width,
            'height': height,
            'bits_per_sample': bits_per_sample,
            'compression': compression,
            'photometric': photometric,
        },
    }


def register_binary_parsers():
    """Register all binary parsers."""
    BINARY_PARSERS['pe'] = pe_parser
    BINARY_PARSERS['elf'] = elf_parser
    BINARY_PARSERS['mach_o'] = mach_o_parser
    BINARY_PARSERS['png'] = png_parser
    BINARY_PARSERS['mp4'] = mp4_parser
    # New parsers
    BINARY_PARSERS['jpeg'] = jpeg_parser
    BINARY_PARSERS['gif'] = gif_parser
    BINARY_PARSERS['zip'] = zip_parser
    BINARY_PARSERS['pdf'] = pdf_parser
    BINARY_PARSERS['wav'] = wav_parser
    BINARY_PARSERS['tiff'] = tiff_parser
