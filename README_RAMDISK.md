# RAM磁盘加速数据加载指南

## 概述

使用RAM磁盘（tmpfs）将数据文件加载到内存中，可以大幅提升数据加载速度（从~120秒降低到~5秒）。

## 快速开始

### 方法1: 使用Python脚本（推荐）

```bash
# 1. 挂载RAM磁盘并复制数据
sudo python utils/setup_ramdisk.py \
    --mount-point /tmp/ramdisk \
    --size 25G \
    --source /home/pci/nas/Healthcare_Robotics_Team/UltrasonicBP/Dataset/processed_data/all_data_dic.npz

# 2. 检查状态
python utils/setup_ramdisk.py --status

# 3. 在config.toml中设置数据路径
# data_path = "/tmp/ramdisk/all_data_dic.npz"

# 4. 训练完成后卸载（可选）
sudo python utils/setup_ramdisk.py --unmount
```

### 方法2: 使用Shell脚本

```bash
# 1. 设置RAM磁盘
chmod +x utils/ramdisk_helper.sh
sudo ./utils/ramdisk_helper.sh setup

# 2. 复制数据文件
./utils/ramdisk_helper.sh copy /path/to/all_data_dic.npz

# 3. 检查状态
./utils/ramdisk_helper.sh status

# 4. 在config.toml中设置数据路径
# data_path = "/tmp/ramdisk/all_data_dic.npz"

# 5. 训练完成后卸载（可选）
sudo ./utils/ramdisk_helper.sh unmount
```

### 方法3: 手动操作

```bash
# 1. 创建挂载点
sudo mkdir -p /tmp/ramdisk

# 2. 挂载tmpfs（25G大小，根据你的内存调整）
sudo mount -t tmpfs -o size=25G tmpfs /tmp/ramdisk

# 3. 复制数据文件
cp /path/to/all_data_dic.npz /tmp/ramdisk/

# 4. 验证
df -h /tmp/ramdisk
ls -lh /tmp/ramdisk/

# 5. 在config.toml中设置
# data_path = "/tmp/ramdisk/all_data_dic.npz"
```

## 配置说明

### 1. 修改config.toml

将数据路径指向RAM磁盘：

```toml
[data]
data_path = "/tmp/ramdisk/all_data_dic.npz"  # 使用RAM磁盘路径
# data_path = "/home/pci/nas/.../all_data_dic.npz"  # 原始路径（注释掉）
```

### 2. 自动检测RAM磁盘

代码会自动检测RAM磁盘：
- 如果config.toml中的路径包含`/tmp/ramdisk`或`/dev/shm`，直接使用
- 如果RAM磁盘已挂载且包含同名文件，自动使用RAM磁盘版本
- 否则使用原始路径

## 性能对比

| 操作 | 传统硬盘 | RAM磁盘 | 提升 |
|------|---------|---------|------|
| 文件加载 | ~121秒 | ~5秒 | **24倍** |
| 数据读取 | 受IO限制 | 内存速度 | **显著提升** |

## 注意事项

1. **内存要求**: 
   - 确保有足够的内存（建议至少30G可用内存）
   - RAM磁盘大小应该略大于数据文件大小（留10-20%余量）

2. **持久性**:
   - RAM磁盘中的数据在系统重启后会丢失
   - 每次重启后需要重新设置RAM磁盘并复制文件

3. **自动卸载**:
   - 系统重启后自动卸载
   - 也可以手动卸载释放内存：`sudo umount /tmp/ramdisk`

4. **多用户环境**:
   - 如果多个用户需要使用，建议使用`/dev/shm`（共享内存）
   - 或者为每个用户创建独立的RAM磁盘

## 故障排查

### 问题1: 挂载失败
```bash
# 检查是否有root权限
sudo whoami

# 检查挂载点是否存在
ls -ld /tmp/ramdisk

# 检查tmpfs是否支持
cat /proc/filesystems | grep tmpfs
```

### 问题2: 空间不足
```bash
# 检查可用内存
free -h

# 检查RAM磁盘使用情况
df -h /tmp/ramdisk

# 增加RAM磁盘大小（需要先卸载）
sudo umount /tmp/ramdisk
sudo mount -t tmpfs -o size=30G tmpfs /tmp/ramdisk
```

### 问题3: 文件不存在
```bash
# 检查文件是否复制成功
ls -lh /tmp/ramdisk/

# 检查文件大小
du -h /tmp/ramdisk/all_data_dic.npz
```

## 高级用法

### 使用/dev/shm（系统共享内存）

`/dev/shm`是Linux系统默认的tmpfs挂载点，通常大小为物理内存的一半：

```bash
# 检查大小
df -h /dev/shm

# 如果足够大，直接使用
cp /path/to/all_data_dic.npz /dev/shm/
# 在config.toml中设置: data_path = "/dev/shm/all_data_dic.npz"
```

### 自动设置脚本

创建启动脚本自动设置RAM磁盘：

```bash
#!/bin/bash
# auto_setup_ramdisk.sh

MOUNT_POINT="/tmp/ramdisk"
SOURCE="/path/to/all_data_dic.npz"

# 检查是否已挂载
if ! mountpoint -q "$MOUNT_POINT"; then
    echo "设置RAM磁盘..."
    sudo mkdir -p "$MOUNT_POINT"
    sudo mount -t tmpfs -o size=25G tmpfs "$MOUNT_POINT"
fi

# 检查文件是否存在
if [ ! -f "$MOUNT_POINT/$(basename $SOURCE)" ]; then
    echo "复制文件到RAM磁盘..."
    cp "$SOURCE" "$MOUNT_POINT/"
fi

echo "RAM磁盘就绪: $MOUNT_POINT"
```

## 性能监控

训练脚本会自动显示数据加载耗时，对比RAM磁盘和传统硬盘的差异：

```
加载数据...
  检测到RAM磁盘路径: /tmp/ramdisk/all_data_dic.npz
    [load_data_from_npz] 文件加载耗时: 4.85s  ← 从~121秒降低到~5秒
    [load_data_from_npz] 总耗时: 8.12s (归一化耗时: 3.27s)
  ✓ 数据加载完成，耗时: 8.12s
```
