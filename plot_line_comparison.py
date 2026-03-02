"""
Line plots comparing DiSNet vs MODNN across networks 0-3
"""
import matplotlib.pyplot as plt
import numpy as np
import os

# Create plots directory
os.makedirs('plots/line_plots', exist_ok=True)

def load_all_network_data():
    """Load data from all 4 networks"""
    data = {'disnet': {}, 'modnn': {}}
    
    for network_id in range(4):
        disnet_file = f'logs/all_networks/network{network_id}_DiSNet.csv'
        modnn_file = f'logs/all_networks/network{network_id}_MODNN.csv'
        
        if os.path.exists(disnet_file) and os.path.exists(modnn_file):
            data['disnet'][network_id] = np.loadtxt(disnet_file, delimiter=',')
            data['modnn'][network_id] = np.loadtxt(modnn_file, delimiter=',')
    
    return data

def plot_metric_across_networks():
    """
    Line plot showing how each metric varies across networks
    """
    data = load_all_network_data()
    if not data['disnet']:
        print("No data found!")
        return
    
    network_ids = sorted(data['disnet'].keys())
    
    # Calculate metrics
    metrics = {
        'latency': {'disnet': [], 'modnn': [], 'ylabel': 'Latency (seconds)', 'title': 'Latency'},
        'top1_acc': {'disnet': [], 'modnn': [], 'ylabel': 'Top-1 Accuracy (%)', 'title': 'Top-1 Accuracy'},
        'top5_acc': {'disnet': [], 'modnn': [], 'ylabel': 'Top-5 Accuracy (%)', 'title': 'Top-5 Accuracy'}
    }
    
    for net_id in network_ids:
        # Latency (column 0)
        metrics['latency']['disnet'].append(np.mean(data['disnet'][net_id][:, 0]))
        metrics['latency']['modnn'].append(np.mean(data['modnn'][net_id][:, 0]))
        
        # Top-1 accuracy (column 2)
        metrics['top1_acc']['disnet'].append(np.mean(data['disnet'][net_id][:, 2]))
        metrics['top1_acc']['modnn'].append(np.mean(data['modnn'][net_id][:, 2]))
        
        # Top-5 accuracy (column 3)
        metrics['top5_acc']['disnet'].append(np.mean(data['disnet'][net_id][:, 3]))
        metrics['top5_acc']['modnn'].append(np.mean(data['modnn'][net_id][:, 3]))
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Performance Metrics Across Networks (DiSNet vs MODNN)', 
                 fontsize=16, fontweight='bold', y=1.02)
    
    for idx, (key, metric_data) in enumerate(metrics.items()):
        ax = axes[idx]
        
        # Plot lines with markers
        ax.plot(network_ids, metric_data['disnet'], 'o-', linewidth=2.5, 
                markersize=10, label='DiSNet', color='#2E86AB', markeredgewidth=2, 
                markeredgecolor='white')
        ax.plot(network_ids, metric_data['modnn'], 's-', linewidth=2.5, 
                markersize=10, label='MODNN', color='#E63946', markeredgewidth=2, 
                markeredgecolor='white')
        
        ax.set_xlabel('Network ID', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric_data['ylabel'], fontsize=12, fontweight='bold')
        ax.set_title(metric_data['title'], fontsize=13, fontweight='bold')
        ax.set_xticks(network_ids)
        ax.legend(fontsize=11, loc='best')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(-0.3, 3.3)
    
    plt.tight_layout()
    plt.savefig('plots/line_plots/metrics_across_networks.png', dpi=300, bbox_inches='tight')
    plt.savefig('plots/line_plots/metrics_across_networks.pdf', bbox_inches='tight')
    print("✓ Saved: plots/line_plots/metrics_across_networks.png/pdf")
    plt.close()

def plot_speedup_and_accuracy():
    """
    Dual-axis line plot: speedup and accuracy difference across networks
    """
    data = load_all_network_data()
    if not data['disnet']:
        print("No data found!")
        return
    
    network_ids = sorted(data['disnet'].keys())
    
    # Calculate metrics
    speedups = []
    top1_diff = []
    top5_diff = []
    
    for net_id in network_ids:
        # Speedup
        disnet_lat = np.mean(data['disnet'][net_id][:, 0])
        modnn_lat = np.mean(data['modnn'][net_id][:, 0])
        speedups.append(modnn_lat / disnet_lat)
        
        # Accuracy differences
        disnet_top1 = np.mean(data['disnet'][net_id][:, 2])
        modnn_top1 = np.mean(data['modnn'][net_id][:, 2])
        top1_diff.append(disnet_top1 - modnn_top1)
        
        disnet_top5 = np.mean(data['disnet'][net_id][:, 3])
        modnn_top5 = np.mean(data['modnn'][net_id][:, 3])
        top5_diff.append(disnet_top5 - modnn_top5)
    
    # Create figure with dual y-axis
    fig, ax1 = plt.subplots(figsize=(12, 7))
    
    # Speedup on left axis
    color1 = '#2E86AB'
    ax1.set_xlabel('Network ID', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Speedup (MODNN/DiSNet)', fontsize=13, fontweight='bold', color=color1)
    line1 = ax1.plot(network_ids, speedups, 'o-', linewidth=3, markersize=12, 
                     label='Speedup', color=color1, markeredgewidth=2, 
                     markeredgecolor='white')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.axhline(y=1, color='gray', linestyle='--', linewidth=2, alpha=0.5)
    ax1.grid(True, alpha=0.3, linestyle='--', axis='x')
    
    # Accuracy difference on right axis
    ax2 = ax1.twinx()
    color2 = '#F77F00'
    color3 = '#06A77D'
    ax2.set_ylabel('Accuracy Difference (DiSNet - MODNN) %', fontsize=13, 
                   fontweight='bold', color=color2)
    line2 = ax2.plot(network_ids, top1_diff, 's-', linewidth=3, markersize=12, 
                     label='Top-1 Δ', color=color2, markeredgewidth=2, 
                     markeredgecolor='white')
    line3 = ax2.plot(network_ids, top5_diff, '^-', linewidth=3, markersize=12, 
                     label='Top-5 Δ', color=color3, markeredgewidth=2, 
                     markeredgecolor='white')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.5)
    
    # Combine legends
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', fontsize=11)
    
    ax1.set_xticks(network_ids)
    ax1.set_xlim(-0.3, 3.3)
    
    plt.title('Speedup vs Accuracy Trade-off Across Networks', 
              fontsize=15, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('plots/line_plots/speedup_and_accuracy.png', dpi=300, bbox_inches='tight')
    plt.savefig('plots/line_plots/speedup_and_accuracy.pdf', bbox_inches='tight')
    print("✓ Saved: plots/line_plots/speedup_and_accuracy.png/pdf")
    plt.close()

if __name__ == '__main__':
    print("\n=== Generating Line Plots for DiSNet vs MODNN ===\n")
    
    print("[1/2] Metrics across networks...")
    plot_metric_across_networks()
    
    print("[2/2] Speedup and accuracy trade-off...")
    plot_speedup_and_accuracy()
    
    print("\n✓ Line plots generated successfully!")
    print("  → plots/line_plots/")
