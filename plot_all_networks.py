"""
Plot results from all 4 network experiments
"""
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

# Create plots directory
os.makedirs('plots/all_networks', exist_ok=True)

def plot_all_networks_latency_only():
    """
    Plot latency comparison for all 4 networks - LATENCY ONLY
    """
    
    # Load data for all networks
    network_ids = []
    disnet_latencies = []
    modnn_latencies = []
    speedups = []
    
    for network_id in range(4):
        disnet_file = f'logs/all_networks/network{network_id}_DiSNet.csv'
        modnn_file = f'logs/all_networks/network{network_id}_MODNN.csv'
        
        if not os.path.exists(disnet_file) or not os.path.exists(modnn_file):
            print(f"Warning: Files for network {network_id} not found. Skipping...")
            continue
        
        # Load data
        disnet_data = np.loadtxt(disnet_file, delimiter=',')
        modnn_data = np.loadtxt(modnn_file, delimiter=',')
        
        network_ids.append(network_id)
        disnet_latencies.append(disnet_data[:, 0])
        modnn_latencies.append(modnn_data[:, 0])
        speedups.append(np.mean(modnn_data[:, 0]) / np.mean(disnet_data[:, 0]))
    
    if not network_ids:
        print("No data files found! Please run run_experiments.py first.")
        return
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('All Networks - Latency Comparison (DiSNet vs MODNN)', 
                 fontsize=16, fontweight='bold')
    
    colors_disnet = ['#2E86AB', '#3FA7D6', '#59C3C3', '#74D3AE']
    colors_modnn = ['#A23B72', '#C73866', '#E63946', '#F77F00']
    
    # Plot 1: Mean latency per network
    ax1 = axes[0, 0]
    x = np.arange(len(network_ids))
    width = 0.35
    
    disnet_means = [np.mean(lat) for lat in disnet_latencies]
    modnn_means = [np.mean(lat) for lat in modnn_latencies]
    disnet_stds = [np.std(lat) for lat in disnet_latencies]
    modnn_stds = [np.std(lat) for lat in modnn_latencies]
    
    bars1 = ax1.bar(x - width/2, disnet_means, width, yerr=disnet_stds,
                    label='DiSNet', color='#2E86AB', alpha=0.7, capsize=5)
    bars2 = ax1.bar(x + width/2, modnn_means, width, yerr=modnn_stds,
                    label='MODNN', color='#A23B72', alpha=0.7, capsize=5)
    
    ax1.set_xlabel('Network ID', fontsize=11)
    ax1.set_ylabel('Mean Latency (seconds)', fontsize=11)
    ax1.set_title('Mean Latency by Network', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'Net {i}' for i in network_ids])
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Speedup per network
    ax2 = axes[0, 1]
    bars = ax2.bar(network_ids, speedups, color='#F77F00', alpha=0.7, 
                   edgecolor='black', linewidth=1.5)
    ax2.axhline(y=1, color='r', linestyle='--', linewidth=2, label='No Speedup')
    ax2.set_xlabel('Network ID', fontsize=11)
    ax2.set_ylabel('Speedup (MODNN/DiSNet)', fontsize=11)
    ax2.set_title('Speedup by Network', fontsize=12, fontweight='bold')
    ax2.set_xticks(network_ids)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, speedup in zip(bars, speedups):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{speedup:.2f}x',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Plot 3: Box plots - DiSNet
    ax3 = axes[1, 0]
    bp1 = ax3.boxplot(disnet_latencies, labels=[f'Net {i}' for i in network_ids],
                      patch_artist=True, showmeans=True,
                      meanprops=dict(marker='D', markerfacecolor='green', markersize=8))
    
    for patch, color in zip(bp1['boxes'], colors_disnet):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax3.set_xlabel('Network ID', fontsize=11)
    ax3.set_ylabel('Latency (seconds)', fontsize=11)
    ax3.set_title('DiSNet Latency Distribution', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Box plots - MODNN
    ax4 = axes[1, 1]
    bp2 = ax4.boxplot(modnn_latencies, labels=[f'Net {i}' for i in network_ids],
                      patch_artist=True, showmeans=True,
                      meanprops=dict(marker='D', markerfacecolor='green', markersize=8))
    
    for patch, color in zip(bp2['boxes'], colors_modnn):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax4.set_xlabel('Network ID', fontsize=11)
    ax4.set_ylabel('Latency (seconds)', fontsize=11)
    ax4.set_title('MODNN Latency Distribution', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # Save
    output_file = 'plots/all_networks/latency_only_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    output_file_pdf = 'plots/all_networks/latency_only_comparison.pdf'
    plt.savefig(output_file_pdf, bbox_inches='tight')
    print(f"Saved: {output_file_pdf}")
    
    plt.show()


def plot_all_networks_latency_and_accuracy():
    """
    Plot latency AND accuracy comparison for all 4 networks
    """
    
    # Load data for all networks
    network_ids = []
    disnet_data_all = []
    modnn_data_all = []
    
    for network_id in range(4):
        disnet_file = f'logs/all_networks/network{network_id}_DiSNet.csv'
        modnn_file = f'logs/all_networks/network{network_id}_MODNN.csv'
        
        if not os.path.exists(disnet_file) or not os.path.exists(modnn_file):
            continue
        
        network_ids.append(network_id)
        disnet_data_all.append(np.loadtxt(disnet_file, delimiter=','))
        modnn_data_all.append(np.loadtxt(modnn_file, delimiter=','))
    
    if not network_ids:
        print("No data files found! Please run run_experiments.py first.")
        return
    
    # Create figure with 3x2 subplots
    fig, axes = plt.subplots(3, 2, figsize=(14, 16))
    fig.suptitle('All Networks - Latency & Accuracy Comparison', 
                 fontsize=16, fontweight='bold')
    
    x = np.arange(len(network_ids))
    width = 0.35
    
    # Extract metrics
    disnet_lat_means = [np.mean(data[:, 0]) for data in disnet_data_all]
    modnn_lat_means = [np.mean(data[:, 0]) for data in modnn_data_all]
    disnet_top1_means = [np.mean(data[:, 2]) * 100 for data in disnet_data_all]
    modnn_top1_means = [np.mean(data[:, 2]) * 100 for data in modnn_data_all]
    disnet_top5_means = [np.mean(data[:, 3]) * 100 for data in disnet_data_all]
    modnn_top5_means = [np.mean(data[:, 3]) * 100 for data in modnn_data_all]
    speedups = [modnn_lat_means[i] / disnet_lat_means[i] for i in range(len(network_ids))]
    
    # Row 1: Latency
    # Plot 1: Mean latency
    ax1 = axes[0, 0]
    bars1 = ax1.bar(x - width/2, disnet_lat_means, width, label='DiSNet', 
                    color='#2E86AB', alpha=0.7)
    bars2 = ax1.bar(x + width/2, modnn_lat_means, width, label='MODNN', 
                    color='#A23B72', alpha=0.7)
    ax1.set_xlabel('Network ID', fontsize=11)
    ax1.set_ylabel('Mean Latency (seconds)', fontsize=11)
    ax1.set_title('Mean Latency by Network', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'Net {i}' for i in network_ids])
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Speedup
    ax2 = axes[0, 1]
    bars = ax2.bar(network_ids, speedups, color='#F77F00', alpha=0.7, edgecolor='black')
    ax2.axhline(y=1, color='r', linestyle='--', linewidth=2)
    ax2.set_xlabel('Network ID', fontsize=11)
    ax2.set_ylabel('Speedup (MODNN/DiSNet)', fontsize=11)
    ax2.set_title('Speedup by Network', fontsize=12, fontweight='bold')
    ax2.set_xticks(network_ids)
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, speedup in zip(bars, speedups):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{speedup:.2f}x', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Row 2: Top-1 Accuracy
    # Plot 3: Top-1 Accuracy
    ax3 = axes[1, 0]
    bars1 = ax3.bar(x - width/2, disnet_top1_means, width, label='DiSNet', 
                    color='#2E86AB', alpha=0.7)
    bars2 = ax3.bar(x + width/2, modnn_top1_means, width, label='MODNN', 
                    color='#A23B72', alpha=0.7)
    ax3.set_xlabel('Network ID', fontsize=11)
    ax3.set_ylabel('Top-1 Accuracy (%)', fontsize=11)
    ax3.set_title('Top-1 Accuracy by Network', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels([f'Net {i}' for i in network_ids])
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_ylim([0, 100])
    
    # Plot 4: Top-1 Accuracy difference
    ax4 = axes[1, 1]
    top1_diff = [disnet_top1_means[i] - modnn_top1_means[i] for i in range(len(network_ids))]
    colors = ['green' if d > 0 else 'red' for d in top1_diff]
    bars = ax4.bar(network_ids, top1_diff, color=colors, alpha=0.7, edgecolor='black')
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax4.set_xlabel('Network ID', fontsize=11)
    ax4.set_ylabel('Top-1 Accuracy Difference (%)', fontsize=11)
    ax4.set_title('Top-1 Accuracy: DiSNet - MODNN', fontsize=12, fontweight='bold')
    ax4.set_xticks(network_ids)
    ax4.grid(True, alpha=0.3, axis='y')
    
    for bar, diff in zip(bars, top1_diff):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{diff:+.2f}%', ha='center', 
                va='bottom' if diff > 0 else 'top', fontsize=10, fontweight='bold')
    
    # Row 3: Top-5 Accuracy
    # Plot 5: Top-5 Accuracy
    ax5 = axes[2, 0]
    bars1 = ax5.bar(x - width/2, disnet_top5_means, width, label='DiSNet', 
                    color='#2E86AB', alpha=0.7)
    bars2 = ax5.bar(x + width/2, modnn_top5_means, width, label='MODNN', 
                    color='#A23B72', alpha=0.7)
    ax5.set_xlabel('Network ID', fontsize=11)
    ax5.set_ylabel('Top-5 Accuracy (%)', fontsize=11)
    ax5.set_title('Top-5 Accuracy by Network', fontsize=12, fontweight='bold')
    ax5.set_xticks(x)
    ax5.set_xticklabels([f'Net {i}' for i in network_ids])
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3, axis='y')
    ax5.set_ylim([0, 100])
    
    # Plot 6: Top-5 Accuracy difference
    ax6 = axes[2, 1]
    top5_diff = [disnet_top5_means[i] - modnn_top5_means[i] for i in range(len(network_ids))]
    colors = ['green' if d > 0 else 'red' for d in top5_diff]
    bars = ax6.bar(network_ids, top5_diff, color=colors, alpha=0.7, edgecolor='black')
    ax6.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax6.set_xlabel('Network ID', fontsize=11)
    ax6.set_ylabel('Top-5 Accuracy Difference (%)', fontsize=11)
    ax6.set_title('Top-5 Accuracy: DiSNet - MODNN', fontsize=12, fontweight='bold')
    ax6.set_xticks(network_ids)
    ax6.grid(True, alpha=0.3, axis='y')
    
    for bar, diff in zip(bars, top5_diff):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height,
                f'{diff:+.2f}%', ha='center', 
                va='bottom' if diff > 0 else 'top', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    # Save
    output_file = 'plots/all_networks/latency_and_accuracy_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    output_file_pdf = 'plots/all_networks/latency_and_accuracy_comparison.pdf'
    plt.savefig(output_file_pdf, bbox_inches='tight')
    print(f"Saved: {output_file_pdf}")
    
    plt.show()


if __name__ == '__main__':
    print("="*80)
    print("Plotting All Networks Comparison")
    print("="*80)
    
    print("\n[1/2] Generating Latency-Only Plots...")
    plot_all_networks_latency_only()
    
    print("\n[2/2] Generating Latency & Accuracy Combined Plots...")
    plot_all_networks_latency_and_accuracy()
    
    print("\n" + "="*80)
    print("All plots generated successfully!")
    print("="*80)
