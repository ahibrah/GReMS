"""
Advanced plots for scientific report: Trade-offs, Statistical Analysis, Per-Network Details
"""
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy import stats

# Create plots directory
os.makedirs('plots/advanced', exist_ok=True)

def load_all_data():
    """Load data from all 4 networks"""
    data = {'disnet': [], 'modnn': [], 'network_ids': []}
    
    for network_id in range(4):
        disnet_file = f'logs/all_networks/network{network_id}_DiSNet.csv'
        modnn_file = f'logs/all_networks/network{network_id}_MODNN.csv'
        
        if not os.path.exists(disnet_file) or not os.path.exists(modnn_file):
            continue
        
        data['network_ids'].append(network_id)
        data['disnet'].append(np.loadtxt(disnet_file, delimiter=','))
        data['modnn'].append(np.loadtxt(modnn_file, delimiter=','))
    
    return data


def plot_tradeoff_analysis():
    """
    Plot 1: Trade-off Analysis - Latency vs Accuracy
    Shows the Pareto front and efficiency of methods
    """
    data = load_all_data()
    
    if not data['network_ids']:
        print("No data found!")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Trade-off Analysis: Latency vs Accuracy', fontsize=16, fontweight='bold')
    
    colors = plt.cm.Set2(np.linspace(0, 1, 4))
    
    # Plot 1: Top-1 Accuracy vs Latency
    ax1 = axes[0]
    for i, net_id in enumerate(data['network_ids']):
        disnet = data['disnet'][i]
        modnn = data['modnn'][i]
        
        # Mean values for scatter
        disnet_lat = np.mean(disnet[:, 0])
        disnet_acc = np.mean(disnet[:, 2]) * 100
        modnn_lat = np.mean(modnn[:, 0])
        modnn_acc = np.mean(modnn[:, 2]) * 100
        
        # DiSNet points
        ax1.scatter(disnet_lat, disnet_acc, s=200, marker='o', 
                   color=colors[i], label=f'Net {net_id} - DiSNet',
                   edgecolors='black', linewidth=2, alpha=0.8, zorder=5)
        
        # MODNN points
        ax1.scatter(modnn_lat, modnn_acc, s=200, marker='s', 
                   color=colors[i], label=f'Net {net_id} - MODNN',
                   edgecolors='black', linewidth=2, alpha=0.6, zorder=4)
        
        # Draw arrow from MODNN to DiSNet
        ax1.annotate('', xy=(disnet_lat, disnet_acc), xytext=(modnn_lat, modnn_acc),
                    arrowprops=dict(arrowstyle='->', lw=2, color=colors[i], alpha=0.5))
    
    ax1.set_xlabel('Latency (seconds)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Top-1 Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Top-1 Accuracy vs Latency', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=8, loc='best', ncol=2)
    
    # Add ideal region annotation
    ax1.annotate('Ideal Region\n(Low Latency,\nHigh Accuracy)', 
                xy=(0.05, 0.95), xycoords='axes fraction',
                fontsize=10, ha='left', va='top',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.3))
    
    # Plot 2: Top-5 Accuracy vs Latency
    ax2 = axes[1]
    for i, net_id in enumerate(data['network_ids']):
        disnet = data['disnet'][i]
        modnn = data['modnn'][i]
        
        disnet_lat = np.mean(disnet[:, 0])
        disnet_acc = np.mean(disnet[:, 3]) * 100
        modnn_lat = np.mean(modnn[:, 0])
        modnn_acc = np.mean(modnn[:, 3]) * 100
        
        ax2.scatter(disnet_lat, disnet_acc, s=200, marker='o', 
                   color=colors[i], label=f'Net {net_id} - DiSNet',
                   edgecolors='black', linewidth=2, alpha=0.8, zorder=5)
        
        ax2.scatter(modnn_lat, modnn_acc, s=200, marker='s', 
                   color=colors[i], label=f'Net {net_id} - MODNN',
                   edgecolors='black', linewidth=2, alpha=0.6, zorder=4)
        
        ax2.annotate('', xy=(disnet_lat, disnet_acc), xytext=(modnn_lat, modnn_acc),
                    arrowprops=dict(arrowstyle='->', lw=2, color=colors[i], alpha=0.5))
    
    ax2.set_xlabel('Latency (seconds)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Top-5 Accuracy (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Top-5 Accuracy vs Latency', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=8, loc='best', ncol=2)
    
    plt.tight_layout()
    
    output_file = 'plots/advanced/tradeoff_latency_vs_accuracy.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    output_file_pdf = 'plots/advanced/tradeoff_latency_vs_accuracy.pdf'
    plt.savefig(output_file_pdf, bbox_inches='tight')
    print(f"Saved: {output_file_pdf}")
    
    plt.show()


def plot_statistical_comparison():
    """
    Plot 2: Statistical Comparison with Confidence Intervals and Significance Tests
    """
    data = load_all_data()
    
    if not data['network_ids']:
        print("No data found!")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('Statistical Analysis with 95% Confidence Intervals', 
                 fontsize=16, fontweight='bold')
    
    x = np.arange(len(data['network_ids']))
    width = 0.35
    
    # Calculate statistics for each metric
    disnet_lat_means = []
    disnet_lat_cis = []
    modnn_lat_means = []
    modnn_lat_cis = []
    p_values_lat = []
    
    disnet_top1_means = []
    disnet_top1_cis = []
    modnn_top1_means = []
    modnn_top1_cis = []
    p_values_top1 = []
    
    for i, net_id in enumerate(data['network_ids']):
        disnet = data['disnet'][i]
        modnn = data['modnn'][i]
        
        # Latency statistics
        disnet_lat_mean = np.mean(disnet[:, 0])
        disnet_lat_sem = stats.sem(disnet[:, 0])
        disnet_lat_ci = disnet_lat_sem * stats.t.ppf(0.975, len(disnet[:, 0])-1)
        
        modnn_lat_mean = np.mean(modnn[:, 0])
        modnn_lat_sem = stats.sem(modnn[:, 0])
        modnn_lat_ci = modnn_lat_sem * stats.t.ppf(0.975, len(modnn[:, 0])-1)
        
        # t-test for latency
        _, p_lat = stats.ttest_ind(disnet[:, 0], modnn[:, 0])
        
        disnet_lat_means.append(disnet_lat_mean)
        disnet_lat_cis.append(disnet_lat_ci)
        modnn_lat_means.append(modnn_lat_mean)
        modnn_lat_cis.append(modnn_lat_ci)
        p_values_lat.append(p_lat)
        
        # Top-1 Accuracy statistics
        disnet_top1_mean = np.mean(disnet[:, 2]) * 100
        disnet_top1_sem = stats.sem(disnet[:, 2]) * 100
        disnet_top1_ci = disnet_top1_sem * stats.t.ppf(0.975, len(disnet[:, 2])-1)
        
        modnn_top1_mean = np.mean(modnn[:, 2]) * 100
        modnn_top1_sem = stats.sem(modnn[:, 2]) * 100
        modnn_top1_ci = modnn_top1_sem * stats.t.ppf(0.975, len(modnn[:, 2])-1)
        
        # t-test for accuracy
        _, p_top1 = stats.ttest_ind(disnet[:, 2], modnn[:, 2])
        
        disnet_top1_means.append(disnet_top1_mean)
        disnet_top1_cis.append(disnet_top1_ci)
        modnn_top1_means.append(modnn_top1_mean)
        modnn_top1_cis.append(modnn_top1_ci)
        p_values_top1.append(p_top1)
    
    # Plot 1: Latency with CI
    ax1 = axes[0, 0]
    bars1 = ax1.bar(x - width/2, disnet_lat_means, width, yerr=disnet_lat_cis,
                    label='DiSNet', color='#2E86AB', alpha=0.8, capsize=5)
    bars2 = ax1.bar(x + width/2, modnn_lat_means, width, yerr=modnn_lat_cis,
                    label='MODNN', color='#A23B72', alpha=0.8, capsize=5)
    
    ax1.set_xlabel('Network ID', fontsize=11)
    ax1.set_ylabel('Latency (seconds)', fontsize=11)
    ax1.set_title('Mean Latency with 95% CI', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'Net {i}' for i in data['network_ids']])
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add significance stars
    for i, (bar1, bar2, pval) in enumerate(zip(bars1, bars2, p_values_lat)):
        if pval < 0.001:
            sig = '***'
        elif pval < 0.01:
            sig = '**'
        elif pval < 0.05:
            sig = '*'
        else:
            sig = 'ns'
        
        y_max = max(bar1.get_height() + disnet_lat_cis[i], 
                   bar2.get_height() + modnn_lat_cis[i])
        ax1.text(i, y_max * 1.05, sig, ha='center', fontsize=12, fontweight='bold')
    
    # Plot 2: Top-1 Accuracy with CI
    ax2 = axes[0, 1]
    bars1 = ax2.bar(x - width/2, disnet_top1_means, width, yerr=disnet_top1_cis,
                    label='DiSNet', color='#2E86AB', alpha=0.8, capsize=5)
    bars2 = ax2.bar(x + width/2, modnn_top1_means, width, yerr=modnn_top1_cis,
                    label='MODNN', color='#A23B72', alpha=0.8, capsize=5)
    
    ax2.set_xlabel('Network ID', fontsize=11)
    ax2.set_ylabel('Top-1 Accuracy (%)', fontsize=11)
    ax2.set_title('Mean Top-1 Accuracy with 95% CI', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'Net {i}' for i in data['network_ids']])
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_ylim([0, 100])
    
    # Add significance stars
    for i, (bar1, bar2, pval) in enumerate(zip(bars1, bars2, p_values_top1)):
        if pval < 0.001:
            sig = '***'
        elif pval < 0.01:
            sig = '**'
        elif pval < 0.05:
            sig = '*'
        else:
            sig = 'ns'
        
        y_max = max(bar1.get_height() + disnet_top1_cis[i], 
                   bar2.get_height() + modnn_top1_cis[i])
        ax2.text(i, min(y_max * 1.02, 98), sig, ha='center', fontsize=12, fontweight='bold')
    
    # Plot 3: Violin plot - Latency Distribution
    ax3 = axes[1, 0]
    positions = []
    plot_data = []
    labels = []
    colors_list = []
    
    for i, net_id in enumerate(data['network_ids']):
        positions.extend([i*3, i*3+1])
        plot_data.extend([data['disnet'][i][:, 0], data['modnn'][i][:, 0]])
        labels.extend([f'N{net_id}\nDiS', f'N{net_id}\nMOD'])
        colors_list.extend(['#2E86AB', '#A23B72'])
    
    parts = ax3.violinplot(plot_data, positions=positions, widths=0.7,
                           showmeans=True, showmedians=True)
    
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors_list[i])
        pc.set_alpha(0.7)
    
    ax3.set_ylabel('Latency (seconds)', fontsize=11)
    ax3.set_title('Latency Distribution (Violin Plot)', fontsize=12, fontweight='bold')
    ax3.set_xticks(positions)
    ax3.set_xticklabels(labels, fontsize=8)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: P-value significance table
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Create table data
    table_data = [['Network', 'Metric', 'p-value', 'Significance']]
    
    for i, net_id in enumerate(data['network_ids']):
        table_data.append([f'Net {net_id}', 'Latency', f'{p_values_lat[i]:.2e}',
                          '✓✓✓' if p_values_lat[i] < 0.001 else '✓✓' if p_values_lat[i] < 0.01 else '✓' if p_values_lat[i] < 0.05 else '×'])
        table_data.append(['', 'Top-1 Acc', f'{p_values_top1[i]:.2e}',
                          '✓✓✓' if p_values_top1[i] < 0.001 else '✓✓' if p_values_top1[i] < 0.01 else '✓' if p_values_top1[i] < 0.05 else '×'])
    
    table = ax4.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.2, 0.25, 0.3, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header row
    for i in range(4):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax4.set_title('Statistical Significance (t-test)\n*** p<0.001, ** p<0.01, * p<0.05', 
                 fontsize=12, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    output_file = 'plots/advanced/statistical_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    output_file_pdf = 'plots/advanced/statistical_comparison.pdf'
    plt.savefig(output_file_pdf, bbox_inches='tight')
    print(f"Saved: {output_file_pdf}")
    
    plt.show()


def plot_per_network_details():
    """
    Plot 3: Detailed per-network comparison
    """
    data = load_all_data()
    
    if not data['network_ids']:
        print("No data found!")
        return
    
    num_networks = len(data['network_ids'])
    fig, axes = plt.subplots(num_networks, 2, figsize=(14, 4*num_networks))
    fig.suptitle('Per-Network Detailed Analysis', fontsize=16, fontweight='bold')
    
    for idx, net_id in enumerate(data['network_ids']):
        disnet = data['disnet'][idx]
        modnn = data['modnn'][idx]
        
        # Plot 1: Latency runs
        ax1 = axes[idx, 0] if num_networks > 1 else axes[0]
        runs = np.arange(len(disnet[:, 0]))
        
        ax1.plot(runs, disnet[:, 0], 'b-', label='DiSNet', linewidth=1.5, alpha=0.7)
        ax1.plot(runs, modnn[:, 0], 'r-', label='MODNN', linewidth=1.5, alpha=0.7)
        ax1.fill_between(runs, disnet[:, 0], alpha=0.2, color='blue')
        ax1.fill_between(runs, modnn[:, 0], alpha=0.2, color='red')
        
        ax1.set_xlabel('Run Number', fontsize=10)
        ax1.set_ylabel('Latency (seconds)', fontsize=10)
        ax1.set_title(f'Network {net_id} - Latency per Run', fontsize=11, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Combined metrics
        ax2 = axes[idx, 1] if num_networks > 1 else axes[1]
        
        metrics = ['Latency\n(norm)', 'Top-1 Acc\n(norm)', 'Top-5 Acc\n(norm)', 'Speedup']
        
        # Normalize to [0, 1]
        disnet_lat_norm = 1 - (np.mean(disnet[:, 0]) / max(np.mean(disnet[:, 0]), np.mean(modnn[:, 0])))
        modnn_lat_norm = 1 - (np.mean(modnn[:, 0]) / max(np.mean(disnet[:, 0]), np.mean(modnn[:, 0])))
        
        disnet_top1_norm = np.mean(disnet[:, 2])
        modnn_top1_norm = np.mean(modnn[:, 2])
        
        disnet_top5_norm = np.mean(disnet[:, 3])
        modnn_top5_norm = np.mean(modnn[:, 3])
        
        speedup_disnet = 1.0
        speedup_modnn = np.mean(disnet[:, 0]) / np.mean(modnn[:, 0])
        
        disnet_values = [disnet_lat_norm, disnet_top1_norm, disnet_top5_norm, speedup_disnet]
        modnn_values = [modnn_lat_norm, modnn_top1_norm, modnn_top5_norm, speedup_modnn]
        
        x_pos = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax2.bar(x_pos - width/2, disnet_values, width, label='DiSNet', 
                       color='#2E86AB', alpha=0.8)
        bars2 = ax2.bar(x_pos + width/2, modnn_values, width, label='MODNN', 
                       color='#A23B72', alpha=0.8)
        
        ax2.set_ylabel('Normalized Score', fontsize=10)
        ax2.set_title(f'Network {net_id} - Normalized Metrics', fontsize=11, fontweight='bold')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(metrics, fontsize=9)
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_ylim([0, 1.2])
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.2f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    output_file = 'plots/advanced/per_network_details.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    output_file_pdf = 'plots/advanced/per_network_details.pdf'
    plt.savefig(output_file_pdf, bbox_inches='tight')
    print(f"Saved: {output_file_pdf}")
    
    plt.show()


if __name__ == '__main__':
    print("="*80)
    print("Advanced Comparison Plots for Scientific Report")
    print("="*80)
    
    print("\n[1/3] Generating Trade-off Analysis (Latency vs Accuracy)...")
    plot_tradeoff_analysis()
    
    print("\n[2/3] Generating Statistical Comparison (CI + Significance Tests)...")
    plot_statistical_comparison()
    
    print("\n[3/3] Generating Per-Network Detailed Analysis...")
    plot_per_network_details()
    
    print("\n" + "="*80)
    print("All advanced plots generated successfully!")
    print("Check plots/advanced/ folder")
    print("="*80)
