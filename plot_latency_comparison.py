import matplotlib.pyplot as plt
import numpy as np
import os

# Create plots directory if it doesn't exist
os.makedirs('plots', exist_ok=True)

def plot_latency_only():
    """
    Plot ONLY latency comparison between DiSNet and MODNN
    CSV Format: latency, energy, top1_accuracy, top5_accuracy
    """
    
    # Read data from CSV files
    disnet_file = 'logs/num_nodes_energy/0_2_0_DiSNet.csv'
    modnn_file = 'logs/num_nodes_energy/0_2_0_MODNN.csv'
    
    # Load data
    disnet_data = np.loadtxt(disnet_file, delimiter=',')
    modnn_data = np.loadtxt(modnn_file, delimiter=',')
    
    # Extract only latency (column 0)
    disnet_latency = disnet_data[:, 0]
    modnn_latency = modnn_data[:, 0]
    
    # Calculate statistics
    disnet_mean = np.mean(disnet_latency)
    disnet_std = np.std(disnet_latency)
    modnn_mean = np.mean(modnn_latency)
    modnn_std = np.std(modnn_latency)
    
    speedup = modnn_mean / disnet_mean
    
    print("=" * 60)
    print("LATENCY COMPARISON: DiSNet vs MODNN")
    print("=" * 60)
    print(f"DiSNet - Mean: {disnet_mean:.4f}s, Std: {disnet_std:.4f}s")
    print(f"MODNN  - Mean: {modnn_mean:.4f}s, Std: {modnn_std:.4f}s")
    print(f"Speedup: {speedup:.2f}x")
    print(f"Latency Reduction: {((modnn_mean - disnet_mean) / modnn_mean * 100):.2f}%")
    print("=" * 60)
    
    # Create figure with 4 subplots focusing on latency
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('DiSNet vs MODNN - Latency Analysis', fontsize=16, fontweight='bold')
    
    # 1. Line plot - Latency over runs
    ax1 = axes[0, 0]
    runs = np.arange(len(disnet_latency))
    ax1.plot(runs, disnet_latency, 'b-', label='DiSNet', linewidth=2, alpha=0.7)
    ax1.plot(runs, modnn_latency, 'r-', label='MODNN', linewidth=2, alpha=0.7)
    ax1.set_xlabel('Run Number', fontsize=11)
    ax1.set_ylabel('Latency (seconds)', fontsize=11)
    ax1.set_title('Latency per Run', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. Bar chart - Mean comparison
    ax2 = axes[0, 1]
    methods = ['DiSNet', 'MODNN']
    means = [disnet_mean, modnn_mean]
    stds = [disnet_std, modnn_std]
    colors = ['#2E86AB', '#A23B72']
    
    bars = ax2.bar(methods, means, yerr=stds, color=colors, alpha=0.7, 
                   capsize=10, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Latency (seconds)', fontsize=11)
    ax2.set_title('Mean Latency Comparison', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + std,
                f'{mean:.3f}s\n±{std:.3f}s',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 3. Histogram - Distribution
    ax3 = axes[1, 0]
    ax3.hist(disnet_latency, bins=20, alpha=0.6, label='DiSNet', color='blue', edgecolor='black')
    ax3.hist(modnn_latency, bins=20, alpha=0.6, label='MODNN', color='red', edgecolor='black')
    ax3.set_xlabel('Latency (seconds)', fontsize=11)
    ax3.set_ylabel('Frequency', fontsize=11)
    ax3.set_title('Latency Distribution', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # 4. Box plot - Statistical comparison
    ax4 = axes[1, 1]
    box_data = [disnet_latency, modnn_latency]
    bp = ax4.boxplot(box_data, labels=methods, patch_artist=True,
                     widths=0.6, showmeans=True,
                     meanprops=dict(marker='D', markerfacecolor='green', markersize=8))
    
    # Color the boxes
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax4.set_ylabel('Latency (seconds)', fontsize=11)
    ax4.set_title('Latency Statistical Distribution', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add speedup annotation
    ax4.text(0.5, 0.95, f'Speedup: {speedup:.2f}x', 
             transform=ax4.transAxes, fontsize=12, fontweight='bold',
             verticalalignment='top', horizontalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save plot
    output_file = 'plots/latency_only.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to: {output_file}")
    
    # Also save as PDF for publication quality
    output_file_pdf = 'plots/latency_only.pdf'
    plt.savefig(output_file_pdf, bbox_inches='tight')
    print(f"PDF saved to: {output_file_pdf}")
    
    plt.show()


def plot_latency_and_accuracy():
    """
    Plot combined latency AND accuracy comparison between DiSNet and MODNN
    CSV Format: latency, energy, top1_accuracy, top5_accuracy
    """
    
    # Read data from CSV files
    disnet_file = 'logs/num_nodes_energy/0_2_0_DiSNet.csv'
    modnn_file = 'logs/num_nodes_energy/0_2_0_MODNN.csv'
    
    # Load data
    disnet_data = np.loadtxt(disnet_file, delimiter=',')
    modnn_data = np.loadtxt(modnn_file, delimiter=',')
    
    # Extract columns: [latency, energy, top1_acc, top5_acc]
    disnet_latency = disnet_data[:, 0]
    disnet_top1_acc = disnet_data[:, 2]
    disnet_top5_acc = disnet_data[:, 3]
    
    modnn_latency = modnn_data[:, 0]
    modnn_top1_acc = modnn_data[:, 2]
    modnn_top5_acc = modnn_data[:, 3]
    
    # Calculate statistics - Latency
    disnet_lat_mean = np.mean(disnet_latency)
    disnet_lat_std = np.std(disnet_latency)
    modnn_lat_mean = np.mean(modnn_latency)
    modnn_lat_std = np.std(modnn_latency)
    
    # Calculate statistics - Accuracy
    disnet_top1_mean = np.mean(disnet_top1_acc)
    disnet_top5_mean = np.mean(disnet_top5_acc)
    modnn_top1_mean = np.mean(modnn_top1_acc)
    modnn_top5_mean = np.mean(modnn_top5_acc)
    
    speedup = modnn_lat_mean / disnet_lat_mean
    
    print("\n" + "=" * 60)
    print("LATENCY & ACCURACY COMPARISON: DiSNet vs MODNN")
    print("=" * 60)
    print(f"LATENCY:")
    print(f"  DiSNet - Mean: {disnet_lat_mean:.4f}s, Std: {disnet_lat_std:.4f}s")
    print(f"  MODNN  - Mean: {modnn_lat_mean:.4f}s, Std: {modnn_lat_std:.4f}s")
    print(f"  Speedup: {speedup:.2f}x")
    print(f"  Latency Reduction: {((modnn_lat_mean - disnet_lat_mean) / modnn_lat_mean * 100):.2f}%")
    print(f"\nACCURACY:")
    print(f"  DiSNet - Top-1: {disnet_top1_mean*100:.2f}%, Top-5: {disnet_top5_mean*100:.2f}%")
    print(f"  MODNN  - Top-1: {modnn_top1_mean*100:.2f}%, Top-5: {modnn_top5_mean*100:.2f}%")
    print(f"  Top-1 Diff: {(disnet_top1_mean - modnn_top1_mean)*100:+.2f}%")
    print(f"  Top-5 Diff: {(disnet_top5_mean - modnn_top5_mean)*100:+.2f}%")
    print("=" * 60)
    
    # Create figure with 6 subplots (3x2)
    fig, axes = plt.subplots(3, 2, figsize=(14, 16))
    fig.suptitle('DiSNet vs MODNN - Latency & Accuracy Analysis', fontsize=16, fontweight='bold')
    
    methods = ['DiSNet', 'MODNN']
    colors = ['#2E86AB', '#A23B72']
    runs = np.arange(len(disnet_latency))
    
    # Row 1: Latency Analysis
    # 1. Latency over runs (line plot)
    ax1 = axes[0, 0]
    ax1.plot(runs, disnet_latency, 'b-', label='DiSNet', linewidth=2, alpha=0.7)
    ax1.plot(runs, modnn_latency, 'r-', label='MODNN', linewidth=2, alpha=0.7)
    ax1.set_xlabel('Run Number', fontsize=11)
    ax1.set_ylabel('Latency (seconds)', fontsize=11)
    ax1.set_title('Latency per Run', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. Mean latency comparison (bar chart)
    ax2 = axes[0, 1]
    means = [disnet_lat_mean, modnn_lat_mean]
    stds = [disnet_lat_std, modnn_lat_std]
    bars = ax2.bar(methods, means, yerr=stds, color=colors, alpha=0.7, 
                   capsize=10, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Latency (seconds)', fontsize=11)
    ax2.set_title('Mean Latency Comparison', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + std,
                f'{mean:.3f}s\n±{std:.4f}s',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Row 2: Accuracy Analysis
    # 3. Top-1 Accuracy over runs
    ax3 = axes[1, 0]
    ax3.plot(runs, disnet_top1_acc * 100, 'b-', label='DiSNet', linewidth=2, alpha=0.7)
    ax3.plot(runs, modnn_top1_acc * 100, 'r-', label='MODNN', linewidth=2, alpha=0.7)
    ax3.set_xlabel('Run Number', fontsize=11)
    ax3.set_ylabel('Top-1 Accuracy (%)', fontsize=11)
    ax3.set_title('Top-1 Accuracy per Run', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 100])
    
    # 4. Top-5 Accuracy over runs
    ax4 = axes[1, 1]
    ax4.plot(runs, disnet_top5_acc * 100, 'b-', label='DiSNet', linewidth=2, alpha=0.7)
    ax4.plot(runs, modnn_top5_acc * 100, 'r-', label='MODNN', linewidth=2, alpha=0.7)
    ax4.set_xlabel('Run Number', fontsize=11)
    ax4.set_ylabel('Top-5 Accuracy (%)', fontsize=11)
    ax4.set_title('Top-5 Accuracy per Run', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([0, 100])
    
    # Row 3: Mean Accuracy Comparisons
    # 5. Mean Top-1 Accuracy
    ax5 = axes[2, 0]
    top1_means = [disnet_top1_mean * 100, modnn_top1_mean * 100]
    bars = ax5.bar(methods, top1_means, color=colors, alpha=0.7, 
                   edgecolor='black', linewidth=1.5)
    ax5.set_ylabel('Top-1 Accuracy (%)', fontsize=11)
    ax5.set_title('Mean Top-1 Accuracy Comparison', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y')
    ax5.set_ylim([0, 100])
    
    for bar, acc in zip(bars, top1_means):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 6. Mean Top-5 Accuracy
    ax6 = axes[2, 1]
    top5_means = [disnet_top5_mean * 100, modnn_top5_mean * 100]
    bars = ax6.bar(methods, top5_means, color=colors, alpha=0.7, 
                   edgecolor='black', linewidth=1.5)
    ax6.set_ylabel('Top-5 Accuracy (%)', fontsize=11)
    ax6.set_title('Mean Top-5 Accuracy Comparison', fontsize=12, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')
    ax6.set_ylim([0, 100])
    
    for bar, acc in zip(bars, top5_means):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    # Save plot
    output_file = 'plots/latency_and_accuracy.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to: {output_file}")
    
    # Also save as PDF
    output_file_pdf = 'plots/latency_and_accuracy.pdf'
    plt.savefig(output_file_pdf, bbox_inches='tight')
    print(f"PDF saved to: {output_file_pdf}")
    
    plt.show()


def plot_all_experiments():
    """
    Plot all available experiments from logs directory with latency and accuracy
    """
    import glob
    
    # Find all DiSNet CSV files
    disnet_files = sorted(glob.glob('logs/num_nodes_energy/*_DiSNet.csv'))
    
    if not disnet_files:
        print("No experiment files found in logs/num_nodes_energy/")
        return
    
    # Create comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('All Experiments - Latency & Accuracy Comparison', fontsize=16, fontweight='bold')
    
    experiment_names = []
    disnet_means = []
    modnn_means = []
    speedups = []
    disnet_top1_accs = []
    modnn_top1_accs = []
    disnet_top5_accs = []
    modnn_top5_accs = []
    
    for disnet_file in disnet_files:
        # Get experiment name
        exp_name = os.path.basename(disnet_file).replace('_DiSNet.csv', '')
        modnn_file = disnet_file.replace('_DiSNet.csv', '_MODNN.csv')
        
        if not os.path.exists(modnn_file):
            continue
        
        # Load data
        disnet_data = np.loadtxt(disnet_file, delimiter=',')
        modnn_data = np.loadtxt(modnn_file, delimiter=',')
        
        disnet_mean = np.mean(disnet_data[:, 0])
        modnn_mean = np.mean(modnn_data[:, 0])
        
        experiment_names.append(exp_name)
        disnet_means.append(disnet_mean)
        modnn_means.append(modnn_mean)
        speedups.append(modnn_mean / disnet_mean)
        
        # Accuracy data
        disnet_top1_accs.append(np.mean(disnet_data[:, 2]) * 100)
        modnn_top1_accs.append(np.mean(modnn_data[:, 2]) * 100)
        disnet_top5_accs.append(np.mean(disnet_data[:, 3]) * 100)
        modnn_top5_accs.append(np.mean(modnn_data[:, 3]) * 100)
    
    x = np.arange(len(experiment_names))
    width = 0.35
    
    # Plot 1: Latency comparison
    ax1 = axes[0, 0]
    bars1 = ax1.bar(x - width/2, disnet_means, width, label='DiSNet', color='#2E86AB', alpha=0.7)
    bars2 = ax1.bar(x + width/2, modnn_means, width, label='MODNN', color='#A23B72', alpha=0.7)
    
    ax1.set_xlabel('Experiment', fontsize=11)
    ax1.set_ylabel('Mean Latency (seconds)', fontsize=11)
    ax1.set_title('Mean Latency by Experiment', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(experiment_names, rotation=45, ha='right')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Speedup
    ax2 = axes[0, 1]
    bars = ax2.bar(experiment_names, speedups, color='#F77F00', alpha=0.7, edgecolor='black')
    ax2.axhline(y=1, color='r', linestyle='--', linewidth=2, label='No Speedup')
    ax2.set_xlabel('Experiment', fontsize=11)
    ax2.set_ylabel('Speedup (MODNN/DiSNet)', fontsize=11)
    ax2.set_title('Speedup by Experiment', fontsize=12, fontweight='bold')
    ax2.set_xticklabels(experiment_names, rotation=45, ha='right')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, speedup in zip(bars, speedups):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{speedup:.2f}x',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Plot 3: Top-1 Accuracy comparison
    ax3 = axes[1, 0]
    bars1 = ax3.bar(x - width/2, disnet_top1_accs, width, label='DiSNet', color='#2E86AB', alpha=0.7)
    bars2 = ax3.bar(x + width/2, modnn_top1_accs, width, label='MODNN', color='#A23B72', alpha=0.7)
    
    ax3.set_xlabel('Experiment', fontsize=11)
    ax3.set_ylabel('Top-1 Accuracy (%)', fontsize=11)
    ax3.set_title('Top-1 Accuracy by Experiment', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(experiment_names, rotation=45, ha='right')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_ylim([0, 100])
    
    # Plot 4: Top-5 Accuracy comparison
    ax4 = axes[1, 1]
    bars1 = ax4.bar(x - width/2, disnet_top5_accs, width, label='DiSNet', color='#2E86AB', alpha=0.7)
    bars2 = ax4.bar(x + width/2, modnn_top5_accs, width, label='MODNN', color='#A23B72', alpha=0.7)
    
    ax4.set_xlabel('Experiment', fontsize=11)
    ax4.set_ylabel('Top-5 Accuracy (%)', fontsize=11)
    ax4.set_title('Top-5 Accuracy by Experiment', fontsize=12, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(experiment_names, rotation=45, ha='right')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_ylim([0, 100])
    
    plt.tight_layout()
    
    # Save
    output_file = 'plots/all_experiments_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nAll experiments plot saved to: {output_file}")
    
    plt.show()


if __name__ == '__main__':
    print("=" * 60)
    print("DiSNet vs MODNN - Plotting Analysis")
    print("=" * 60)
    
    # Plot 1: Latency Only
    print("\n[1/3] Generating Latency-Only Plots...")
    plot_latency_only()
    
    # Plot 2: Latency and Accuracy Combined
    print("\n[2/3] Generating Latency & Accuracy Combined Plots...")
    plot_latency_and_accuracy()
    
    # Plot 3: All Experiments
    print("\n[3/3] Generating All Experiments Comparison...")
    plot_all_experiments()
    
    print("\n" + "=" * 60)
    print("All plots generated successfully!")
    print("=" * 60)
