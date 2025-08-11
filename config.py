config = {
    # Model parameters
    'graph_heads': 4,
    'theta': 0.5,
    'gcn_dim': 32,
    'mlp_dim': 16,

    # Data augmentation probabilities
    'prob_m1': 0.1,           # Demographics masking probability
    'prob_m2': 0.1,
    'prob_m3': 0.1,
    'prob_m4': 0.1,
    'prob_edge': 0.5,         # Edge dropping probability

    # Contrastive learning parameters
    'tau': 0.5,               # Temperature
    'alpha': 0.5,             # Weight for original view
    'beta': 0.4,              # Weight for augmented view
    'lambda_imp': 0.8,

    # Training parameters
    'dropout': 0.4,            
    'epochs': 50,              
    'lr': 0.0005,              
    'weight_decay': 1e-4,      
    'patience': 20,            

    'val_size': 0.2,          # 20% validation
    'test_size': 0.2,         # 20% test
    'batch_size': 64,
    'random_state': 42,

    'data_paths': {
        'obs_periods': 'Features/observation_periods.csv',
        'm1_features': 'Features/m1_features.csv',
        'm2_features': 'Features/m2_features.csv',
        'm3_features': 'Features/m3_features.csv',
        'm4_features': 'Features/m4_features.csv'
    },
    
    'save_model_path': 'best_model.pth',
    'save_history_path': 'training_history.png'
}