import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, accuracy_score
import os

# --- Configuration ---
# Update these paths if your CSVs are named differently
FILES = {
    "EfficientNet": "batch_results_efficientnet.csv",
    "ResNet": "batch_results_resnet.csv",
    "ViT": "batch_results_vit.csv"
}

# The columns based on your raw data format: 133,Combined,1,1.0000,FAKE,1.0000
COLUMNS = ['id', 'dataset', 'true_label', 'probability', 'pred_class', 'confidence']

def load_data():
    data = {}
    for model_name, file_path in FILES.items():
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, header=0)
            data[model_name] = df
            print(f"✅ Loaded {model_name} results ({len(df)} samples)")
        else:
            print(f"⚠️ Warning: Could not find {file_path}")
    return data

def plot_roc_curves(data):
    plt.figure(figsize=(10, 8))
    
    for model_name, df in data.items():
        fpr, tpr, _ = roc_curve(df['true_label'], df['probability'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (Real predicted as Fake)')
    plt.ylabel('True Positive Rate (Fake predicted correctly)')
    plt.title('Receiver Operating Characteristic (ROC) Comparison')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig('roc_comparison.png', dpi=300, bbox_inches='tight')
    print("📈 Saved ROC curve to roc_comparison.png")

def plot_confusion_matrices(data):
    fig, axes = plt.subplots(1, len(data), figsize=(6 * len(data), 5))
    if len(data) == 1: axes = [axes] # Handle case if only 1 model is loaded
    
    for ax, (model_name, df) in zip(axes, data.items()):
        cm = confusion_matrix(df['true_label'], (df['probability'] > 0.5).astype(int))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                    xticklabels=['Predicted Real', 'Predicted Fake'],
                    yticklabels=['Actual Real', 'Actual Fake'])
        ax.set_title(f'{model_name} Confusion Matrix')
        
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("📊 Saved Confusion Matrices to confusion_matrices.png")

def plot_dataset_accuracy(data):
    results = []
    
    for model_name, df in data.items():
        # Check if the inference script logged the actual dataset names or just 'Combined'
        datasets_present = df['dataset'].unique()
        
        for ds in datasets_present:
            subset = df[df['dataset'] == ds]
            acc = accuracy_score(subset['true_label'], (subset['probability'] > 0.5).astype(int))
            results.append({'Model': model_name, 'Dataset': ds, 'Accuracy': acc * 100})
            
    results_df = pd.DataFrame(results)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(data=results_df, x='Model', y='Accuracy', hue='Dataset')
    plt.title('Model Accuracy by Dataset (Domain Shift Resilience)')
    plt.ylabel('Accuracy (%)')
    plt.ylim(0, 100)
    
    # Add actual percentages on top of the bars
    for container in plt.gca().containers:
        plt.gca().bar_label(container, fmt='%.1f%%', padding=3)
        
    plt.savefig('dataset_accuracy_bar.png', dpi=300, bbox_inches='tight')
    print("📉 Saved Dataset Accuracy chart to dataset_accuracy_bar.png")

if __name__ == "__main__":
    print("🚀 Starting Model Evaluation...")
    model_data = load_data()
    
    if not model_data:
        print("❌ No CSV files loaded. Exiting.")
    else:
        plot_roc_curves(model_data)
        plot_confusion_matrices(model_data)
        plot_dataset_accuracy(model_data)
        print("🎉 Evaluation complete! Check your project folder for the PNG images.")