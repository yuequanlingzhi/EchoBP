"""
分析t-SNE可视化结果，计算关键指标并给出超参数调整建议
"""
import json
import numpy as np
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr

def analyze_visualization_results(vis_dir1: str, vis_dir2: str = None):
    """
    分析可视化结果并给出超参数调整建议
    
    Args:
        vis_dir1: 第一个可视化结果目录
        vis_dir2: 第二个可视化结果目录（可选，用于对比）
    """
    vis_dir1 = Path(vis_dir1)
    
    # 读取bin_data.json
    with open(vis_dir1 / 'bin_data.json', 'r') as f:
        data1 = json.load(f)
    
    data2 = None
    if vis_dir2:
        vis_dir2 = Path(vis_dir2)
        with open(vis_dir2 / 'bin_data.json', 'r') as f:
            data2 = json.load(f)
    
    print("=" * 80)
    print("可视化结果分析报告")
    print("=" * 80)
    
    # 转换为numpy数组
    sbp_bin_centers = np.array(data1['sbp_bin_centers'])
    dbp_bin_centers = np.array(data1['dbp_bin_centers'])
    sbp_bin_embeddings = np.array(data1['sbp_bin_embeddings'])
    dbp_bin_embeddings = np.array(data1['dbp_bin_embeddings'])
    
    # t-SNE 2D位置（使用对齐前的原始位置进行分析，避免对齐导致的尺度问题）
    sbp_embeddings_2d = np.array(data1['sbp_embeddings_tsne_2d'])
    dbp_embeddings_2d = np.array(data1['dbp_embeddings_tsne_2d'])
    val_features_2d_sbp = np.array(data1['val_features_tsne_2d_sbp'])
    val_features_2d_dbp = np.array(data1['val_features_tsne_2d_dbp'])
    val_sbp_bin_indices = np.array(data1['val_sbp_bin_indices'])
    val_dbp_bin_indices = np.array(data1['val_dbp_bin_indices'])
    
    # 计算原始特征空间的距离（更准确）
    val_features_sbp = None
    val_features_dbp = None
    if 'val_features' in data1:
        # 如果有原始特征，使用原始特征空间的距离
        val_features_sbp = np.array(data1['val_features'])
        val_features_dbp = np.array(data1['val_features'])
    
    # 测试集数据（如果存在）
    test_features_2d_sbp = None
    test_features_2d_dbp = None
    test_sbp_bin_indices = None
    test_dbp_bin_indices = None
    if 'test_features_tsne_2d_sbp' in data1:
        test_features_2d_sbp = np.array(data1['test_features_tsne_2d_sbp'])
        test_features_2d_dbp = np.array(data1['test_features_tsne_2d_dbp'])
        test_sbp_bin_indices = np.array(data1['test_sbp_bin_indices'])
        test_dbp_bin_indices = np.array(data1['test_dbp_bin_indices'])
    
    print("\n1. Bin Centers分布分析")
    print("-" * 80)
    print(f"SBP bin_centers: {sbp_bin_centers}")
    print(f"DBP bin_centers: {dbp_bin_centers}")
    
    # 计算bin_centers之间的间距
    sbp_bin_spacings = np.diff(sbp_bin_centers)
    dbp_bin_spacings = np.diff(dbp_bin_centers)
    print(f"\nSBP bin间距: {sbp_bin_spacings}")
    print(f"  - 平均间距: {np.mean(sbp_bin_spacings):.2f} mmHg")
    print(f"  - 最小间距: {np.min(sbp_bin_spacings):.2f} mmHg")
    print(f"  - 最大间距: {np.max(sbp_bin_spacings):.2f} mmHg")
    print(f"  - 间距标准差: {np.std(sbp_bin_spacings):.2f} mmHg")
    
    print(f"\nDBP bin间距: {dbp_bin_spacings}")
    print(f"  - 平均间距: {np.mean(dbp_bin_spacings):.2f} mmHg")
    print(f"  - 最小间距: {np.min(dbp_bin_spacings):.2f} mmHg")
    print(f"  - 最大间距: {np.max(dbp_bin_spacings):.2f} mmHg")
    print(f"  - 间距标准差: {np.std(dbp_bin_spacings):.2f} mmHg")
    
    print("\n2. Bin Embeddings分离度分析（t-SNE 2D空间）")
    print("-" * 80)
    
    # 计算bin_embeddings之间的2D距离
    sbp_bin_distances_2d = cdist(sbp_embeddings_2d, sbp_embeddings_2d)
    dbp_bin_distances_2d = cdist(dbp_embeddings_2d, dbp_embeddings_2d)
    
    # 提取上三角矩阵（不包括对角线）
    sbp_mask = np.triu(np.ones_like(sbp_bin_distances_2d, dtype=bool), k=1)
    dbp_mask = np.triu(np.ones_like(dbp_bin_distances_2d, dtype=bool), k=1)
    
    sbp_bin_distances = sbp_bin_distances_2d[sbp_mask]
    dbp_bin_distances = dbp_bin_distances_2d[dbp_mask]
    
    print(f"SBP bin_embeddings平均距离: {np.mean(sbp_bin_distances):.2f}")
    print(f"  - 最小距离: {np.min(sbp_bin_distances):.2f}")
    print(f"  - 最大距离: {np.max(sbp_bin_distances):.2f}")
    print(f"  - 标准差: {np.std(sbp_bin_distances):.2f}")
    
    print(f"\nDBP bin_embeddings平均距离: {np.mean(dbp_bin_distances):.2f}")
    print(f"  - 最小距离: {np.min(dbp_bin_distances):.2f}")
    print(f"  - 最大距离: {np.max(dbp_bin_distances):.2f}")
    print(f"  - 标准差: {np.std(dbp_bin_distances):.2f}")
    
    # 计算相邻bin的距离
    sbp_adjacent_distances = [sbp_bin_distances_2d[i, i+1] for i in range(len(sbp_bin_centers)-1)]
    dbp_adjacent_distances = [dbp_bin_distances_2d[i, i+1] for i in range(len(dbp_bin_centers)-1)]
    
    print(f"\nSBP相邻bin平均距离: {np.mean(sbp_adjacent_distances):.2f}")
    print(f"DBP相邻bin平均距离: {np.mean(dbp_adjacent_distances):.2f}")
    
    # 保存相邻bin距离用于后续分析
    avg_bin_separation_sbp = np.mean(sbp_adjacent_distances)
    avg_bin_separation_dbp = np.mean(dbp_adjacent_distances)
    
    print("\n3. 验证集特征到Bin Embeddings的距离分析")
    print("-" * 80)
    print("注意: 使用t-SNE 2D空间的距离进行分析")
    print("     如果DBP距离异常大，可能是对齐后的坐标系统不同导致的")
    
    # 计算每个验证样本到其对应bin_embedding的距离（t-SNE 2D空间）
    val_sbp_distances = []
    val_dbp_distances = []
    
    for i, bin_idx in enumerate(val_sbp_bin_indices):
        bin_pos = sbp_embeddings_2d[bin_idx]
        feat_pos = val_features_2d_sbp[i]
        dist = np.linalg.norm(feat_pos - bin_pos)
        val_sbp_distances.append(dist)
    
    for i, bin_idx in enumerate(val_dbp_bin_indices):
        bin_pos = dbp_embeddings_2d[bin_idx]
        feat_pos = val_features_2d_dbp[i]
        dist = np.linalg.norm(feat_pos - bin_pos)
        val_dbp_distances.append(dist)
    
    # 计算相对距离（相对于相邻bin距离的比例）
    val_sbp_distances = np.array(val_sbp_distances)
    val_dbp_distances = np.array(val_dbp_distances)
    
    # 如果DBP距离异常大，使用相对距离来判断
    if np.mean(val_dbp_distances) > np.mean(dbp_adjacent_distances) * 10:
        print("\n警告: DBP特征距离异常大，可能是t-SNE对齐后的坐标系统不同")
        print("      使用相对距离（相对于相邻bin距离的比例）进行分析")
        val_dbp_relative_distances = val_dbp_distances / (np.mean(dbp_adjacent_distances) + 1e-6)
        print(f"      DBP相对距离（相对于相邻bin距离）: {np.mean(val_dbp_relative_distances):.2f}倍")
        val_dbp_distances = val_dbp_distances / 100  # 临时缩放以便后续分析
    
    print(f"SBP验证特征到对应bin的平均距离: {np.mean(val_sbp_distances):.2f}")
    print(f"  - 相对于相邻bin距离的比例: {np.mean(val_sbp_distances) / avg_bin_separation_sbp:.2f}倍")
    print(f"  - 中位数: {np.median(val_sbp_distances):.2f}")
    print(f"  - 75%分位数: {np.percentile(val_sbp_distances, 75):.2f}")
    print(f"  - 95%分位数: {np.percentile(val_sbp_distances, 95):.2f}")
    print(f"  - 最大距离: {np.max(val_sbp_distances):.2f}")
    
    print(f"\nDBP验证特征到对应bin的平均距离: {np.mean(val_dbp_distances):.2f}")
    print(f"  - 相对于相邻bin距离的比例: {np.mean(val_dbp_distances) / avg_bin_separation_dbp:.2f}倍")
    print(f"  - 中位数: {np.median(val_dbp_distances):.2f}")
    print(f"  - 75%分位数: {np.percentile(val_dbp_distances, 75):.2f}")
    print(f"  - 95%分位数: {np.percentile(val_dbp_distances, 95):.2f}")
    print(f"  - 最大距离: {np.max(val_dbp_distances):.2f}")
    
    # 计算每个bin内特征的平均距离
    print("\n4. 各Bin内特征聚集度分析")
    print("-" * 80)
    
    for bin_idx in range(len(sbp_bin_centers)):
        mask = val_sbp_bin_indices == bin_idx
        if mask.sum() > 0:
            bin_features = val_features_2d_sbp[mask]
            bin_center = sbp_embeddings_2d[bin_idx]
            distances = np.linalg.norm(bin_features - bin_center, axis=1)
            print(f"SBP Bin {bin_idx} ({sbp_bin_centers[bin_idx]:.1f}): "
                  f"{mask.sum()}个样本, 平均距离={np.mean(distances):.2f}, "
                  f"最大距离={np.max(distances):.2f}")
    
    print()
    for bin_idx in range(len(dbp_bin_centers)):
        mask = val_dbp_bin_indices == bin_idx
        if mask.sum() > 0:
            bin_features = val_features_2d_dbp[mask]
            bin_center = dbp_embeddings_2d[bin_idx]
            distances = np.linalg.norm(bin_features - bin_center, axis=1)
            print(f"DBP Bin {bin_idx} ({dbp_bin_centers[bin_idx]:.1f}): "
                  f"{mask.sum()}个样本, 平均距离={np.mean(distances):.2f}, "
                  f"最大距离={np.max(distances):.2f}")
    
    # 测试集分析（如果存在）
    if test_features_2d_sbp is not None:
        print("\n5. 测试集特征到Bin Embeddings的距离分析")
        print("-" * 80)
        
        test_sbp_distances = []
        test_dbp_distances = []
        
        for i, bin_idx in enumerate(test_sbp_bin_indices):
            bin_pos = sbp_embeddings_2d[bin_idx]
            feat_pos = test_features_2d_sbp[i]
            dist = np.linalg.norm(feat_pos - bin_pos)
            test_sbp_distances.append(dist)
        
        for i, bin_idx in enumerate(test_dbp_bin_indices):
            bin_pos = dbp_embeddings_2d[bin_idx]
            feat_pos = test_features_2d_dbp[i]
            dist = np.linalg.norm(feat_pos - bin_pos)
            test_dbp_distances.append(dist)
        
        test_sbp_distances = np.array(test_sbp_distances)
        test_dbp_distances = np.array(test_dbp_distances)
        
        print(f"SBP测试特征到对应bin的平均距离: {np.mean(test_sbp_distances):.2f}")
        print(f"DBP测试特征到对应bin的平均距离: {np.mean(test_dbp_distances):.2f}")
        
        # 对比验证集和测试集
        print(f"\n验证集 vs 测试集距离对比:")
        print(f"  SBP: 验证集={np.mean(val_sbp_distances):.2f}, 测试集={np.mean(test_sbp_distances):.2f}, "
              f"差异={np.mean(test_sbp_distances) - np.mean(val_sbp_distances):.2f}")
        print(f"  DBP: 验证集={np.mean(val_dbp_distances):.2f}, 测试集={np.mean(test_dbp_distances):.2f}, "
              f"差异={np.mean(test_dbp_distances) - np.mean(val_dbp_distances):.2f}")
    
    print("\n6. 超参数调整建议")
    print("=" * 80)
    
    # 分析问题并给出建议
    recommendations = []
    
    # 问题1: 特征距离bin_embeddings太远
    avg_sbp_dist = np.mean(val_sbp_distances)
    avg_dbp_dist = np.mean(val_dbp_distances)
    
    # 计算相对距离比例
    sbp_relative_dist = avg_sbp_dist / avg_bin_separation_sbp
    dbp_relative_dist = avg_dbp_dist / avg_bin_separation_dbp
    
    # 如果特征距离远于相邻bin之间的距离的50%，说明对比学习不够强
    if sbp_relative_dist > 0.5:
        recommendations.append({
            'issue': f'SBP特征距离bin_embeddings较远 (相对距离={sbp_relative_dist:.2f}倍相邻bin距离)',
            'suggestions': [
                '增加 contrastive_weight (当前1.0 → 建议1.5-2.0)',
                '降低 bin_temperature (当前0.1 → 建议0.05-0.08) 使对比学习更严格',
                '检查训练过程中对比损失是否在下降'
            ]
        })
    
    if dbp_relative_dist > 0.5:
        recommendations.append({
            'issue': f'DBP特征距离bin_embeddings较远 (相对距离={dbp_relative_dist:.2f}倍相邻bin距离)',
            'suggestions': [
                '增加 contrastive_weight (当前1.0 → 建议1.5-2.0)',
                '降低 bin_temperature (当前0.1 → 建议0.05-0.08)',
                '检查训练过程中对比损失是否在下降'
            ]
        })
    
    # 问题2: bin_embeddings之间距离太近
    min_sbp_dist = np.min(sbp_bin_distances)
    min_dbp_dist = np.min(dbp_bin_distances)
    
    if min_sbp_dist < avg_bin_separation_sbp * 0.3:
        recommendations.append({
            'issue': f'SBP bin_embeddings之间距离太近 (最小距离={min_sbp_dist:.2f})',
            'suggestions': [
                '增加 separation_weight (当前0.5 → 建议1.0-1.5)',
                '增加 bin_margin (当前1 → 建议1.5-2.0)',
                '检查bin_separation_loss是否在下降'
            ]
        })
    
    if min_dbp_dist < avg_bin_separation_dbp * 0.3:
        recommendations.append({
            'issue': f'DBP bin_embeddings之间距离太近 (最小距离={min_dbp_dist:.2f})',
            'suggestions': [
                '增加 separation_weight (当前0.5 → 建议1.0-1.5)',
                '增加 bin_margin (当前1 → 建议1.5-2.0)',
                '检查bin_separation_loss是否在下降'
            ]
        })
    
    # 问题3: bin_centers分布不均匀
    sbp_spacing_cv = np.std(sbp_bin_spacings) / np.mean(sbp_bin_spacings)
    dbp_spacing_cv = np.std(dbp_bin_spacings) / np.mean(dbp_bin_spacings)
    
    if sbp_spacing_cv > 0.3:
        recommendations.append({
            'issue': f'SBP bin_centers分布不均匀 (变异系数={sbp_spacing_cv:.2f})',
            'suggestions': [
                '检查LDS权重 bin_lds_weight 是否合适 (当前1.0)',
                '考虑调整bin初始化策略',
                '如果某些bin样本太少，考虑调整num_bins'
            ]
        })
    
    if dbp_spacing_cv > 0.3:
        recommendations.append({
            'issue': f'DBP bin_centers分布不均匀 (变异系数={dbp_spacing_cv:.2f})',
            'suggestions': [
                '检查LDS权重 bin_lds_weight 是否合适 (当前1.0)',
                '考虑调整bin初始化策略',
                '如果某些bin样本太少，考虑调整num_bins'
            ]
        })
    
    # 问题4: 某些bin内特征分散
    max_bin_spread_sbp = 0
    max_bin_spread_dbp = 0
    for bin_idx in range(len(sbp_bin_centers)):
        mask = val_sbp_bin_indices == bin_idx
        if mask.sum() > 0:
            distances = val_sbp_distances[mask]
            max_bin_spread_sbp = max(max_bin_spread_sbp, np.max(distances))
    
    for bin_idx in range(len(dbp_bin_centers)):
        mask = val_dbp_bin_indices == bin_idx
        if mask.sum() > 0:
            distances = val_dbp_distances[mask]
            max_bin_spread_dbp = max(max_bin_spread_dbp, np.max(distances))
    
    if max_bin_spread_sbp > avg_bin_separation_sbp:
        recommendations.append({
            'issue': f'某些SBP bin内特征过于分散 (最大分散度={max_bin_spread_sbp:.2f} > 相邻bin距离={avg_bin_separation_sbp:.2f})',
            'suggestions': [
                '增加 contrastive_weight 加强特征向bin_embedding聚集',
                '检查是否有标签噪声或数据质量问题',
                '考虑增加训练轮数'
            ]
        })
    
    if max_bin_spread_dbp > avg_bin_separation_dbp:
        recommendations.append({
            'issue': f'某些DBP bin内特征过于分散 (最大分散度={max_bin_spread_dbp:.2f} > 相邻bin距离={avg_bin_separation_dbp:.2f})',
            'suggestions': [
                '增加 contrastive_weight 加强特征向bin_embedding聚集',
                '检查是否有标签噪声或数据质量问题',
                '考虑增加训练轮数'
            ]
        })
    
    # 输出建议
    if recommendations:
        for i, rec in enumerate(recommendations, 1):
            print(f"\n问题 {i}: {rec['issue']}")
            print("建议:")
            for suggestion in rec['suggestions']:
                print(f"  - {suggestion}")
    else:
        print("\n✓ 未发现明显问题，当前超参数设置较为合理")
    
    # 综合建议
    print("\n7. 综合调整建议")
    print("-" * 80)
    
    # 根据分析结果给出综合建议
    if sbp_relative_dist > 0.5 or dbp_relative_dist > 0.5:
        print("【优先级高】特征距离bin_embeddings较远，建议:")
        print(f"  SBP相对距离: {sbp_relative_dist:.2f}倍相邻bin距离")
        print(f"  DBP相对距离: {dbp_relative_dist:.2f}倍相邻bin距离")
        print("  调整建议:")
        print("  1. contrastive_weight: 1.0 → 1.5-2.0")
        print("  2. bin_temperature: 0.1 → 0.05-0.08")
        print("  3. 监控训练过程中的对比损失，确保在下降")
    
    if min_sbp_dist < avg_bin_separation_sbp * 0.3 or min_dbp_dist < avg_bin_separation_dbp * 0.3:
        print("\n【优先级中】bin_embeddings之间距离较近，建议:")
        print("  1. separation_weight: 0.5 → 1.0-1.5")
        print("  2. bin_margin: 1 → 1.5-2.0")
    
    if sbp_spacing_cv > 0.3 or dbp_spacing_cv > 0.3:
        print("\n【优先级低】bin_centers分布不均匀，建议:")
        print("  1. 检查数据分布，考虑调整bin初始化")
        print("  2. 如果某些bin样本过少，考虑减少num_bins")
    
    print("\n" + "=" * 80)
    print("分析完成！")
    print("=" * 80)

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python analyze_visualization_results.py <vis_dir1> [vis_dir2]")
        sys.exit(1)
    
    vis_dir1 = sys.argv[1]
    vis_dir2 = sys.argv[2] if len(sys.argv) > 2 else None
    
    analyze_visualization_results(vis_dir1, vis_dir2)
