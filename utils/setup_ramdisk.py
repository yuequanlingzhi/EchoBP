#!/usr/bin/env python3
"""
设置RAM磁盘（tmpfs）用于加速数据加载

使用方法：
1. 运行此脚本设置RAM磁盘并复制数据：
   python utils/setup_ramdisk.py --mount-point /tmp/ramdisk --size 20G --source /path/to/all_data_dic.npz

2. 在config.toml中设置data_path为RAM磁盘路径：
   data_path = "/tmp/ramdisk/all_data_dic.npz"

3. 训练完成后，可以卸载RAM磁盘释放内存
"""

import os
import sys
import subprocess
import shutil
import argparse
from pathlib import Path


def check_root():
    """检查是否有root权限"""
    if os.geteuid() != 0:
        print("警告: 需要root权限来挂载tmpfs。")
        print("请使用: sudo python utils/setup_ramdisk.py ...")
        return False
    return True


def mount_ramdisk(mount_point: str, size: str):
    """
    挂载tmpfs RAM磁盘
    
    Args:
        mount_point: 挂载点路径
        size: RAM磁盘大小（如 "20G", "10G"）
    """
    mount_point = Path(mount_point)
    
    # 创建挂载点目录
    mount_point.mkdir(parents=True, exist_ok=True)
    
    # 检查是否已经挂载
    result = subprocess.run(
        ['mountpoint', '-q', str(mount_point)],
        capture_output=True
    )
    if result.returncode == 0:
        print(f"RAM磁盘已经挂载在 {mount_point}")
        return True
    
    # 挂载tmpfs
    print(f"正在挂载RAM磁盘到 {mount_point}，大小: {size}...")
    cmd = ['mount', '-t', 'tmpfs', '-o', f'size={size}', 'tmpfs', str(mount_point)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"错误: 挂载失败")
        print(f"错误信息: {result.stderr}")
        return False
    
    print(f"✓ RAM磁盘挂载成功")
    return True


def copy_data_to_ramdisk(source: str, mount_point: str):
    """
    将数据文件复制到RAM磁盘
    
    Args:
        source: 源文件路径
        mount_point: RAM磁盘挂载点
    """
    source = Path(source)
    mount_point = Path(mount_point)
    
    if not source.exists():
        print(f"错误: 源文件不存在: {source}")
        return False
    
    # 获取文件大小
    file_size = source.stat().st_size
    file_size_gb = file_size / (1024 ** 3)
    print(f"源文件大小: {file_size_gb:.2f} GB")
    
    # 检查RAM磁盘可用空间
    statvfs = os.statvfs(mount_point)
    available = statvfs.f_frsize * statvfs.f_bavail
    available_gb = available / (1024 ** 3)
    print(f"RAM磁盘可用空间: {available_gb:.2f} GB")
    
    if file_size > available:
        print(f"错误: RAM磁盘空间不足！需要 {file_size_gb:.2f} GB，但只有 {available_gb:.2f} GB")
        return False
    
    # 复制文件
    dest = mount_point / source.name
    print(f"正在复制文件到RAM磁盘: {source} -> {dest}")
    print("这可能需要一些时间...")
    
    shutil.copy2(source, dest)
    
    # 验证文件
    if dest.exists() and dest.stat().st_size == file_size:
        print(f"✓ 文件复制成功: {dest}")
        print(f"  文件大小: {dest.stat().st_size / (1024 ** 3):.2f} GB")
        return True
    else:
        print(f"错误: 文件复制验证失败")
        return False


def unmount_ramdisk(mount_point: str):
    """
    卸载RAM磁盘
    
    Args:
        mount_point: 挂载点路径
    """
    mount_point = Path(mount_point)
    
    if not mount_point.exists():
        print(f"挂载点不存在: {mount_point}")
        return False
    
    print(f"正在卸载RAM磁盘: {mount_point}...")
    cmd = ['umount', str(mount_point)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"错误: 卸载失败")
        print(f"错误信息: {result.stderr}")
        return False
    
    print(f"✓ RAM磁盘卸载成功")
    return True


def check_ramdisk_status(mount_point: str):
    """
    检查RAM磁盘状态
    
    Args:
        mount_point: 挂载点路径
    """
    mount_point = Path(mount_point)
    
    result = subprocess.run(
        ['mountpoint', '-q', str(mount_point)],
        capture_output=True
    )
    
    if result.returncode == 0:
        print(f"✓ RAM磁盘已挂载: {mount_point}")
        
        # 显示磁盘使用情况
        statvfs = os.statvfs(mount_point)
        total = statvfs.f_frsize * statvfs.f_blocks
        available = statvfs.f_frsize * statvfs.f_bavail
        used = total - available
        
        print(f"  总大小: {total / (1024 ** 3):.2f} GB")
        print(f"  已使用: {used / (1024 ** 3):.2f} GB")
        print(f"  可用: {available / (1024 ** 3):.2f} GB")
        
        # 列出文件
        files = list(mount_point.iterdir())
        if files:
            print(f"  文件列表:")
            for f in files:
                size = f.stat().st_size / (1024 ** 3)
                print(f"    - {f.name}: {size:.2f} GB")
        return True
    else:
        print(f"✗ RAM磁盘未挂载: {mount_point}")
        return False


def main():
    parser = argparse.ArgumentParser(description='设置RAM磁盘用于加速数据加载')
    parser.add_argument('--mount-point', type=str, default='/tmp/ramdisk',
                        help='RAM磁盘挂载点路径（默认: /tmp/ramdisk）')
    parser.add_argument('--size', type=str, default='20G',
                        help='RAM磁盘大小（默认: 20G，支持K/M/G单位）')
    parser.add_argument('--source', type=str,
                        help='要复制到RAM磁盘的源文件路径（.npz文件）')
    parser.add_argument('--unmount', action='store_true',
                        help='卸载RAM磁盘')
    parser.add_argument('--status', action='store_true',
                        help='检查RAM磁盘状态')
    
    args = parser.parse_args()
    
    if args.status:
        check_ramdisk_status(args.mount_point)
        return
    
    if args.unmount:
        if not check_root():
            sys.exit(1)
        unmount_ramdisk(args.mount_point)
        return
    
    if args.source:
        if not check_root():
            sys.exit(1)
        
        # 挂载RAM磁盘
        if not mount_ramdisk(args.mount_point, args.size):
            sys.exit(1)
        
        # 复制数据文件
        if not copy_data_to_ramdisk(args.source, args.mount_point):
            sys.exit(1)
        
        print("\n" + "=" * 60)
        print("设置完成！")
        print("=" * 60)
        print(f"RAM磁盘路径: {args.mount_point}")
        print(f"数据文件路径: {Path(args.mount_point) / Path(args.source).name}")
        print("\n请在config.toml中设置:")
        print(f'  data_path = "{Path(args.mount_point) / Path(args.source).name}"')
        print("\n注意: 系统重启后RAM磁盘会被清空，需要重新设置")
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
