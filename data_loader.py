import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

device = torch.device("mps" if torch.backends.mps.is_available() else 'cpu')


class PatientDataset(torch.utils.data.Dataset):

    def __init__(self, m1_features, m2_features, m3_features, m4_features, labels, patient_ids):
        self.m1 = torch.tensor(m1_features, dtype=torch.float32)  # Demographics
        self.m2 = torch.tensor(m2_features, dtype=torch.float32)  # Comorbidities
        self.m3 = torch.tensor(m3_features, dtype=torch.float32)  # Lab values (with NaN)
        self.m4 = torch.tensor(m4_features, dtype=torch.float32)  # Medications
        self.labels = torch.tensor(labels, dtype=torch.long)      # MCI=0, ADRD=1
        self.patient_ids = patient_ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'm1': self.m1[idx], 'm2': self.m2[idx], 'm3': self.m3[idx], 'm4': self.m4[idx],
            'label': self.labels[idx], 'patient_id': self.patient_ids[idx]
        }


def load_multimodal_data(m1_path, m2_path, m3_path, m4_path, labels, patient_ids):
    m1_df = pd.read_csv(m1_path)
    m2_df = pd.read_csv(m2_path)
    m3_df = pd.read_csv(m3_path)
    m4_df = pd.read_csv(m4_path)

    m1_features = m1_df.drop('person_id', axis=1).values
    m2_features = m2_df.drop('person_id', axis=1).values
    m3_features = m3_df.drop('person_id', axis=1).values
    m4_features = m4_df.drop('person_id', axis=1).values

    return m1_features, m2_features, m3_features, m4_features


def create_dataloaders(
    m1_features, m2_features, m3_features, m4_features,
    labels, patient_ids, val_size=0.2, test_size=0.2, batch_size=128, random_state=42
):
    indices = np.arange(len(labels))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=random_state, stratify=labels
    )
    adjusted_val_size = val_size / (1 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=adjusted_val_size, random_state=random_state, stratify=labels[train_val_idx]
    )
    m1_train, m1_val, m1_test = m1_features[train_idx].copy(), m1_features[val_idx].copy(), m1_features[test_idx].copy()
    m2_train, m2_val, m2_test = m2_features[train_idx].copy(), m2_features[val_idx].copy(), m2_features[test_idx].copy()
    m3_train, m3_val, m3_test = m3_features[train_idx].copy(), m3_features[val_idx].copy(), m3_features[test_idx].copy()
    m4_train, m4_val, m4_test = m4_features[train_idx].copy(), m4_features[val_idx].copy(), m4_features[test_idx].copy()

    labels_train, labels_val, labels_test = labels[train_idx], labels[val_idx], labels[test_idx]
    ids_train, ids_val, ids_test = patient_ids[train_idx], patient_ids[val_idx], patient_ids[test_idx]

    # M1 Preprocess
    age_scaler = StandardScaler().fit(m1_train[:, 0].reshape(-1, 1))
    m1_train[:, 0] = age_scaler.transform(m1_train[:, 0].reshape(-1, 1)).ravel()
    m1_val[:, 0] = age_scaler.transform(m1_val[:, 0].reshape(-1, 1)).ravel()
    m1_test[:, 0] = age_scaler.transform(m1_test[:, 0].reshape(-1, 1)).ravel()

    # M3 Preprocess
    for j in range(m3_train.shape[1]):
        tr_mask = ~np.isnan(m3_train[:, j])
        if tr_mask.any():
            scaler = StandardScaler().fit(m3_train[tr_mask, j].reshape(-1, 1))
            m3_train[tr_mask, j] = scaler.transform(m3_train[tr_mask, j].reshape(-1, 1)).ravel()
            
            val_mask = ~np.isnan(m3_val[:, j])
            if val_mask.any():
                m3_val[val_mask, j] = scaler.transform(m3_val[val_mask, j].reshape(-1, 1)).ravel()
            
            test_mask = ~np.isnan(m3_test[:, j])
            if test_mask.any():
                m3_test[test_mask, j] = scaler.transform(m3_test[test_mask, j].reshape(-1, 1)).ravel()

    train_dataset = PatientDataset(m1_train, m2_train, m3_train, m4_train, labels_train, ids_train)
    val_dataset = PatientDataset(m1_val, m2_val, m3_val, m4_val, labels_val, ids_val)
    test_dataset = PatientDataset(m1_test, m2_test, m3_test, m4_test, labels_test, ids_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print("\nModality Features:")
    print(f"  M1 shape: {m1_features.shape}")
    print(f"  M2 shape: {m2_features.shape}")
    print(f"  M3 shape: {m3_features.shape}")
    print(f"  M4 shape: {m4_features.shape}")

    print("\nDataset splits:")
    print(f"  Train samples: {len(train_dataset)} ({len(train_dataset)/len(labels):.1%})")
    print(f"  Val samples: {len(val_dataset)} ({len(val_dataset)/len(labels):.1%})")
    print(f"  Test samples: {len(test_dataset)} ({len(test_dataset)/len(labels):.1%})")
    print(f"  Batch size: {batch_size}")

    print("\nClass distributions:")
    print(f"  Train - MCI: {(labels_train==0).sum()}, ADRD: {(labels_train==1).sum()}")
    print(f"  Val   - MCI: {(labels_val==0).sum()}, ADRD: {(labels_val==1).sum()}")
    print(f"  Test  - MCI: {(labels_test==0).sum()}, ADRD: {(labels_test==1).sum()}")


    modality_dims = {
        'm1_dim': train_dataset.m1.shape[1], 'm2_dim': train_dataset.m2.shape[1],
        'm3_dim': train_dataset.m3.shape[1], 'm4_dim': train_dataset.m4.shape[1],
    }

    return train_loader, val_loader, test_loader, modality_dims