import re
import os
from pathlib import Path
from typing import List, Dict


def remove_space_around_letters(text: str) -> str:
    """
    去除字母（A-Z, a-z）前后的空格
    例如：'A 区' -> 'A区', 'B 包点' -> 'B包点'
    """
    # 去除字母前的空格
    text = re.sub(r'\s+([A-Za-z])', r'\1', text)
    # 去除字母后的空格
    text = re.sub(r'([A-Za-z])\s+', r'\1', text)
    return text


def split_tactics_by_sections(text: str, map_name: str, map_name_cn: str, file_type: str) -> List[Dict]:
    """
    按战术章节标题分片（针对 tactics.txt）
    识别格式：1、T 进攻 B 点基本战术
    """
    chunks = []
    current_chunk = []
    current_section = "战术概述"
    
    # 匹配章节标题：数字 +、+ 标题
    pattern = r'^\s*[一二三四五六七八九十百千万零\d]+[、,]\s*'
    
    lines = text.splitlines()
    
    for line in lines:
        match = re.match(pattern, line)
        if match:
            # 保存当前 chunk
            if current_chunk:
                content = '\n'.join(current_chunk).strip()
                if content:
                    content = remove_space_around_letters(content)
                    chunks.append({
                        'content': content,
                        'metadata': {
                            'map_name': map_name,
                            'map_name_cn': map_name_cn,
                            'file_type': file_type,
                            'section': current_section
                        }
                    })
            # 开始新章节
            current_chunk = [line]
            current_section = re.sub(pattern, '', line).strip()
        else:
            current_chunk.append(line)
    
    # 处理最后一个 chunk
    if current_chunk:
        content = '\n'.join(current_chunk).strip()
        if content:
            content = remove_space_around_letters(content)
            chunks.append({
                'content': content,
                'metadata': {
                    'map_name': map_name,
                    'map_name_cn': map_name_cn,
                    'file_type': file_type,
                    'section': current_section
                }
            })
    
    return chunks


def split_map_overview(text: str, map_name: str, map_name_cn: str, file_type: str) -> List[Dict]:
    """
    分割地图概览文件（针对 map_overview.txt）
    按【】标记的章节分割
    """
    chunks = []
    current_chunk = []
    current_section = "基本信息"
    title_skipped = False
    
    # 匹配【章节标题】
    pattern = r'^【([^】]+)】\s*$'
    # 匹配标题行（包含地图名的行）
    title_pattern = r'^' + re.escape(map_name) + r'.*地图概览\s*$'
    
    lines = text.splitlines()
    
    for line in lines:
        # 跳过标题行
        if not title_skipped and re.match(title_pattern, line):
            title_skipped = True
            continue
            
        match = re.match(pattern, line)
        if match:
            # 保存当前 chunk
            if current_chunk:
                content = '\n'.join(current_chunk).strip()
                if content:
                    content = remove_space_around_letters(content)
                    chunks.append({
                        'content': content,
                        'metadata': {
                            'map_name': map_name,
                            'map_name_cn': map_name_cn,
                            'file_type': file_type,
                            'section': current_section
                        }
                    })
            # 开始新章节
            current_chunk = []
            current_section = match.group(1)
        else:
            if line.strip():  # 跳过空行
                current_chunk.append(line)
    
    # 处理最后一个 chunk
    if current_chunk:
        content = '\n'.join(current_chunk).strip()
        if content:
            content = remove_space_around_letters(content)
            chunks.append({
                'content': content,
                'metadata': {
                    'map_name': map_name,
                    'map_name_cn': map_name_cn,
                    'file_type': file_type,
                    'section': current_section
                }
            })
    
    return chunks


def split_callouts(text: str, map_name: str, map_name_cn: str, file_type: str) -> List[Dict]:
    """
    分割点位术语表（针对 callout.txt）
    按【区域】分割，每个区域作为一个 chunk
    """
    chunks = []
    current_chunk = []
    current_section = "A 区"
    title_skipped = False
    
    # 匹配【区域】
    pattern = r'^【([^】]+)】\s*$'
    # 匹配标题行（包含地图名的行）
    title_pattern = r'^' + re.escape(map_name) + r'.*点位术语表\s*$'
    
    lines = text.splitlines()
    
    for line in lines:
        # 跳过标题行
        if not title_skipped and re.match(title_pattern, line):
            title_skipped = True
            continue
            
        match = re.match(pattern, line)
        if match:
            # 保存当前 chunk
            if current_chunk:
                content = '\n'.join(current_chunk).strip()
                if content:
                    content = remove_space_around_letters(content)
                    chunks.append({
                        'content': content,
                        'metadata': {
                            'map_name': map_name,
                            'map_name_cn': map_name_cn,
                            'file_type': file_type,
                            'section': current_section
                        }
                    })
            # 开始新区域
            current_chunk = []
            current_section = match.group(1)
        else:
            if line.strip():  # 跳过空行
                current_chunk.append(line)
    
    # 处理最后一个 chunk
    if current_chunk:
        content = '\n'.join(current_chunk).strip()
        if content:
            content = remove_space_around_letters(content)
            chunks.append({
                'content': content,
                'metadata': {
                    'map_name': map_name,
                    'map_name_cn': map_name_cn,
                    'file_type': file_type,
                    'section': current_section
                }
            })
    
    return chunks


def process_map_directory(map_dir: str) -> List[Dict]:
    """
    处理单个地图文件夹，返回所有 chunks
    """
    all_chunks = []
    map_path = Path(map_dir)
    
    # 从文件夹名提取地图信息
    folder_name = map_path.name
    if '_' in folder_name:
        map_name = folder_name.split('_')[0]
        map_name_cn = folder_name.split('_', 1)[1]
    else:
        map_name = folder_name
        map_name_cn = folder_name
    
    # 处理不同类型的文件
    file_processors = {
        'map_overview.txt': split_map_overview,
        'callout.txt': split_callouts,
        'tactics.txt': split_tactics_by_sections
    }
    
    for filename, processor in file_processors.items():
        file_path = map_path / filename
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            # 提取 file_type（去掉.txt）
            file_type = filename.replace('.txt', '')
            chunks = processor(content, map_name, map_name_cn, file_type)
            all_chunks.extend(chunks)
    
    return all_chunks


def process_all_maps(data_dir: str) -> List[Dict]:
    """
    处理所有地图文件夹
    """
    all_chunks = []
    data_path = Path(data_dir)
    
    # 遍历所有子目录（每张地图）
    for map_dir in data_path.iterdir():
        if map_dir.is_dir():
            chunks = process_map_directory(str(map_dir))
            all_chunks.extend(chunks)
            print(f"处理地图：{map_dir.name}, 生成 {len(chunks)} 个 chunks")
    
    return all_chunks


if __name__ == '__main__':
    # 测试处理当前地图数据
    data_directory = "../data/maps"
    all_chunks = process_all_maps(data_directory)
    
    print(f"\n总计生成 {len(all_chunks)} 个 chunks\n")
    
    # 打印前几个 chunks 预览
    for i, chunk in enumerate(all_chunks[:5]):
        print(f"--- Chunk {i+1} ---")
        print(f"Metadata: {chunk['metadata']}")
        print(f"Content preview: {chunk['content'][:100]}...")
        print()
