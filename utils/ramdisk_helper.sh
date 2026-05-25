#!/bin/bash
# RAM磁盘辅助脚本 - 简化RAM磁盘操作

MOUNT_POINT="/tmp/ramdisk"
SIZE="25G"  # 根据你的内存大小调整，建议留一些余量

case "$1" in
    setup)
        echo "设置RAM磁盘..."
        sudo mkdir -p "$MOUNT_POINT"
        sudo mount -t tmpfs -o size=$SIZE tmpfs "$MOUNT_POINT"
        echo "✓ RAM磁盘已挂载到 $MOUNT_POINT"
        df -h "$MOUNT_POINT"
        ;;
    
    copy)
        if [ -z "$2" ]; then
            echo "用法: $0 copy <source_file>"
            exit 1
        fi
        SOURCE="$2"
        DEST="$MOUNT_POINT/$(basename "$SOURCE")"
        echo "复制文件到RAM磁盘..."
        echo "源文件: $SOURCE"
        echo "目标: $DEST"
        cp "$SOURCE" "$DEST"
        echo "✓ 复制完成"
        ls -lh "$DEST"
        ;;
    
    status)
        if mountpoint -q "$MOUNT_POINT"; then
            echo "✓ RAM磁盘已挂载: $MOUNT_POINT"
            df -h "$MOUNT_POINT"
            echo ""
            echo "文件列表:"
            ls -lh "$MOUNT_POINT"
        else
            echo "✗ RAM磁盘未挂载: $MOUNT_POINT"
        fi
        ;;
    
    unmount)
        echo "卸载RAM磁盘..."
        sudo umount "$MOUNT_POINT"
        echo "✓ RAM磁盘已卸载"
        ;;
    
    *)
        echo "RAM磁盘管理脚本"
        echo ""
        echo "用法: $0 {setup|copy|status|unmount}"
        echo ""
        echo "命令:"
        echo "  setup          - 挂载RAM磁盘"
        echo "  copy <file>    - 复制文件到RAM磁盘"
        echo "  status         - 查看RAM磁盘状态"
        echo "  unmount        - 卸载RAM磁盘"
        echo ""
        echo "示例:"
        echo "  $0 setup"
        echo "  $0 copy /path/to/all_data_dic.npz"
        echo "  $0 status"
        echo "  $0 unmount"
        exit 1
        ;;
esac
