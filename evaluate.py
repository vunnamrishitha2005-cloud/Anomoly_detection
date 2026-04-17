import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd

def plot_confusion_matrix(cm, model_name, output_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(os.path.join(output_path, f'cm_{model_name.lower().replace(" ", "_")}.png'))
    plt.close()

def plot_roc_curves(results, output_path):
    plt.figure(figsize=(10, 8))
    for name, metrics in results.items():
        fpr, tpr, _ = metrics['roc_curve']
        roc_auc = metrics['roc_auc']
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_path, 'roc_curve_comparison.png'))
    plt.close()

def plot_metrics_comparison(results, output_path):
    metrics_names = ['accuracy', 'precision', 'recall', 'f1']
    data = []
    for name, metrics in results.items():
        for m in metrics_names:
            data.append({'Model': name, 'Metric': m.capitalize(), 'Value': metrics[m]})
    
    df_metrics = pd.DataFrame(data)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Metric', y='Value', hue='Model', data=df_metrics)
    plt.title('Model Performance Comparison')
    plt.ylim(0, 1.1)
    plt.savefig(os.path.join(output_path, 'metrics_comparison.png'))
    plt.close()

def plot_class_distribution(y_before, y_after, output_path):
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    sns.countplot(x=y_before)
    plt.title('Class Distribution Before SMOTE')
    
    plt.subplot(1, 2, 2)
    sns.countplot(x=y_after)
    plt.title('Class Distribution After SMOTE')
    
    plt.savefig(os.path.join(output_path, 'class_distribution.png'))
    plt.close()

def plot_feature_importance(model, feature_names, model_name, output_path):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = importances.argsort()[-10:] # Top 10
        
        plt.figure(figsize=(10, 8))
        plt.title(f'Feature Importance - {model_name}')
        plt.barh(range(len(indices)), importances[indices], align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Relative Importance')
        plt.savefig(os.path.join(output_path, f'feature_importance_{model_name.lower().replace(" ", "_")}.png'))
        plt.close()
