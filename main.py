import torch
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from patient_similarity_model import PatientSimilarityModel, compute_imputation_loss, joint_loss
from data_loader import create_dataloaders, load_multimodal_data
from config import config
from utils import setup_seed
import warnings
warnings.filterwarnings("ignore")
device = torch.device("mps" if torch.backends.mps.is_available() else 'cpu')


class PatientSimilarityTrainer:
    def __init__(self):
        self.config = config
        self.device = device
        setup_seed(self.config['random_state'])
        self.load_data()
        self.model = PatientSimilarityModel(
            modality_dims=self.modality_dims,
            graph_heads=self.config['graph_heads'],
            gcn_dim=self.config['gcn_dim'],
            mlp_dim=self.config['mlp_dim'],
            prob_m1=self.config['prob_m1'],
            prob_m2=self.config['prob_m2'],
            prob_m3=self.config['prob_m3'],
            prob_m4=self.config['prob_m4'],
            prob_edge=self.config['prob_edge'],
            tau=self.config['tau'],
            alpha=self.config['alpha'],
            beta=self.config['beta'],
            dropout=self.config['dropout'],
            theta=self.config['theta'],
        ).to(self.device)

        self.optimizer = optim.Adam(
            self.model.parameters(), lr=self.config['lr'],
            weight_decay=self.config['weight_decay']
        )

        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_imputation_loss': [], 'val_imputation_loss': [],
            'train_contrastive_loss': [], 'val_contrastive_loss': []
        }

    def load_data(self):
        obs_periods = pd.read_csv(self.config['data_paths']['obs_periods'])
        labels = obs_periods['patient_type'].map({'MCI': 0, 'ADRD': 1}).values
        patient_ids = obs_periods['person_id'].values

        print(f"\nTotal patients: {len(patient_ids)}")
        print(f"   MCI: {(labels == 0).sum()} ({(labels == 0).mean():.1%})")
        print(f"   ADRD: {(labels == 1).sum()} ({(labels == 1).mean():.1%})")

        m1_processed, m2_processed, m3_processed, m4_processed = load_multimodal_data(
            self.config['data_paths']['m1_features'],
            self.config['data_paths']['m2_features'],
            self.config['data_paths']['m3_features'],
            self.config['data_paths']['m4_features'],
            labels, patient_ids
        )

        self.train_loader, self.val_loader, self.test_loader, self.modality_dims = create_dataloaders(
            m1_processed, m2_processed, m3_processed, m4_processed, labels, patient_ids,
            val_size=self.config['val_size'],
            test_size=self.config['test_size'],
            batch_size=self.config['batch_size'],
            random_state=self.config['random_state']
        )

    def train_epoch(self):
        self.model.train()
        epoch_losses = {'total': [], 'imputation': [], 'contrastive': []}
        for batch in self.train_loader:
            m1 = batch['m1'].to(self.device)
            m2 = batch['m2'].to(self.device)
            m3 = batch['m3'].to(self.device)
            m4 = batch['m4'].to(self.device)

            patient_representations, imputed_modalities, loss_cl, training_masks = self.model(m1, m2, m3, m4)
            original_modalities = {'m1': m1, 'm2': m2, 'm3': m3, 'm4': m4}
            loss_imputation = compute_imputation_loss(original_modalities, imputed_modalities, training_masks)
            total_loss = joint_loss(loss_imputation, loss_cl, lambda_imp=self.config['lambda_imp'])

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            epoch_losses['total'].append(total_loss.item())
            epoch_losses['imputation'].append(loss_imputation.item())
            epoch_losses['contrastive'].append(loss_cl.item())

        return {k: np.mean(v) if v else 0.0 for k, v in epoch_losses.items()}

    def validate_epoch(self):
        self.model.eval()
        epoch_losses = {'total': [], 'imputation': [], 'contrastive': []}

        with torch.no_grad():
            for batch in self.val_loader:
                m1 = batch['m1'].to(self.device)
                m2 = batch['m2'].to(self.device)
                m3 = batch['m3'].to(self.device)
                m4 = batch['m4'].to(self.device)

                patient_representations, imputed_modalities, loss_cl, training_masks = self.model(m1, m2, m3, m4)
                original_modalities = {'m1': m1, 'm2': m2, 'm3': m3, 'm4': m4}
                loss_imputation = compute_imputation_loss(original_modalities, imputed_modalities, training_masks)
                total_loss = joint_loss(loss_imputation, loss_cl, lambda_imp=self.config['lambda_imp'])

                epoch_losses['total'].append(total_loss.item())
                epoch_losses['imputation'].append(loss_imputation.item())
                epoch_losses['contrastive'].append(loss_cl.item())

        return {k: np.mean(v) if v else 0.0 for k, v in epoch_losses.items()}

    def collect_features_and_labels(self, loader):
        self.model.eval()
        reps, raws, labels_all = [], {'m1': [], 'm2': [], 'm3': [], 'm4': []}, []

        with torch.no_grad():
            for batch in loader:
                m1 = batch['m1'].to(self.device)
                m2 = batch['m2'].to(self.device)
                m3 = batch['m3'].to(self.device)
                m4 = batch['m4'].to(self.device)
                labels = batch['label']

                patient_representations, _, _, _ = self.model(m1, m2, m3, m4)

                reps.append(patient_representations.cpu().numpy())
                raws['m1'].append(m1.cpu().numpy())
                raws['m2'].append(m2.cpu().numpy())
                raws['m3'].append(m3.cpu().numpy())
                raws['m4'].append(m4.cpu().numpy())
                labels_all.append(labels.numpy())

        reps = np.vstack(reps)
        for k in raws:
            raws[k] = np.vstack(raws[k])
        labels_all = np.hstack(labels_all)
        return reps, raws, labels_all

    def evaluate_patient_similarity_representations(self):
        print("\nEVALUATION")
        print("-"*20)
        train_reps, train_raws, y_train = self.collect_features_and_labels(self.train_loader)
        test_reps, test_raws, y_test = self.collect_features_and_labels(self.test_loader)
        X_train_raw = np.concatenate([train_raws['m1'], train_raws['m2'], train_raws['m3'], train_raws['m4']], axis=1)
        X_test_raw = np.concatenate([test_raws['m1'], test_raws['m2'], test_raws['m3'], test_raws['m4']], axis=1)

        total_values = X_test_raw.size
        missing_values = np.isnan(X_test_raw).sum()
        missing_rate = missing_values / total_values if total_values > 0 else 0.0
        print(f"Test set: n={len(y_test)}, missing rate={missing_rate:.1%}, rep_dim={test_reps.shape[1]}")

        clf_repr = LogisticRegression(random_state=42, max_iter=1000)
        clf_repr.fit(train_reps, y_train)
        y_pred_repr = clf_repr.predict(test_reps)
        y_prob_repr = clf_repr.predict_proba(test_reps)[:, 1]

        acc_repr = accuracy_score(y_test, y_pred_repr)
        f1_repr = f1_score(y_test, y_pred_repr)
        auc_repr = roc_auc_score(y_test, y_prob_repr)

        print(f"   Accuracy: {acc_repr:.3f}")
        print(f"   F1-Score: {f1_repr:.3f}")
        print(f"   AUC-ROC:  {auc_repr:.3f}")

        return {
            'patient_similarity': {'accuracy': acc_repr, 'f1': f1_repr, 'auc': auc_repr},
            'missing_rate': missing_rate,
        }

    def train(self):
        best_val_loss = float('inf')
        best_epoch = 0
        patience_counter = 0

        print("\nTraining")
        print("-"*20)
        for epoch in range(self.config['epochs']):
            train_metrics = self.train_epoch()
            val_metrics = self.validate_epoch()

            self.history['train_loss'].append(train_metrics['total'])
            self.history['val_loss'].append(val_metrics['total'])
            self.history['train_imputation_loss'].append(train_metrics['imputation'])
            self.history['val_imputation_loss'].append(val_metrics['imputation'])
            self.history['train_contrastive_loss'].append(train_metrics['contrastive'])
            self.history['val_contrastive_loss'].append(val_metrics['contrastive'])

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1:3d}/{self.config['epochs']}: "
                      f"Train={train_metrics['total']:.4f}, "
                      f"Val={val_metrics['total']:.4f} "
                      f"[Imp: {train_metrics['imputation']:.4f}, CL: {train_metrics['contrastive']:.4f}]")

            if val_metrics['total'] < best_val_loss:
                best_val_loss = val_metrics['total']
                best_epoch = epoch
                patience_counter = 0

                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': best_val_loss,
                    'config': self.config,
                    'modality_dims': self.modality_dims
                }, self.config['save_model_path'])
            else:
                patience_counter += 1

            if patience_counter >= self.config['patience']:
                print(f"Early stopping at epoch {epoch+1}")
                break

        checkpoint = torch.load(self.config['save_model_path'], map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"\nLoaded best model from epoch {best_epoch+1} with validation loss: {best_val_loss:.4f}")

        final_results = self.evaluate_patient_similarity_representations()
        return final_results

    def plot_training_history(self):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        epochs = range(1, len(self.history['train_loss']) + 1)

        axes[0].plot(epochs, self.history['train_loss'], label='Train', linewidth=2)
        axes[0].plot(epochs, self.history['val_loss'], label='Validation', linewidth=2)
        axes[0].set_title('Total Loss (Joint Training)', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs, self.history['train_imputation_loss'], label='Train', linewidth=2)
        axes[1].plot(epochs, self.history['val_imputation_loss'], label='Validation', linewidth=2)
        axes[1].set_title('Imputation Loss', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

        axes[2].plot(epochs, self.history['train_contrastive_loss'], label='Train', linewidth=2)
        axes[2].plot(epochs, self.history['val_contrastive_loss'], label='Validation', linewidth=2)
        axes[2].set_title('Contrastive Loss', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('Loss'); axes[2].legend(); axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.config['save_history_path'], dpi=300, bbox_inches='tight')
        print(f"\nTraining plots saved to {self.config['save_history_path']}")
        plt.show()


if __name__ == "__main__":
    trainer = PatientSimilarityTrainer()
    final_results = trainer.train()
    trainer.plot_training_history()

    print("\nPipeline completed successfully!")