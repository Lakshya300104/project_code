"""
FINAL SOLVED SUBMISSION
=======================
- CRASH FIX 1: Explicitly named "Head" layers to prevent H5 name collisions.
- CRASH FIX 2: Saves as 'SavedModel' (Folder) format instead of .h5 to bypass H5py errors.
- ALGORITHM: Grandmaster (MixUp + Stain Jitter + TTA).
"""

import os
import random
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import confusion_matrix, accuracy_score, roc_auc_score
from tensorflow.keras import mixed_precision

# ==================================================================================
# SECTION 1: CONFIGURATION & HARDWARE
# ==================================================================================
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

TARGET_MAG = "40X"
N_FOLDS = 5
IMG_SIZE = (299, 299)
AUTOTUNE = tf.data.AUTOTUNE

BATCH_SIZE_PHASE1 = 32
BATCH_SIZE_PHASE2 = 8

FOLDS_CSV = r"D:\Data\Projects\Data_Science\Breast_Tumor_analysis\Histopathology\Folds.csv"
BREAKHIS_ROOT = r"D:\Data\Projects\Data_Science\Breast_Tumor_analysis\Histopathology"
ULTRASOUND_MODEL_PATH = r"D:\Data\Projects\Data_Science\Breast_Tumor_analysis\Histopathology\ultrasound_CNN_ONLY_WITH_MASK_20260118_100518\final_model.h5"

EPOCHS_PHASE1 = 10
EPOCHS_PHASE2 = 25
LR_PHASE1 = 1e-3
LR_PHASE2 = 1e-5
UNFREEZE_LAST_N = 50
MIXUP_ALPHA = 0.2

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = Path(f"Final_Solved_{TARGET_MAG}_{timestamp}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================================================
# SECTION 2: AUGMENTATION (STAIN JITTER + MIXUP)
# ==================================================================================
@tf.function
def rgb_to_od(img): return -tf.math.log(tf.clip_by_value(img, 1e-6, 1.0))
@tf.function
def od_to_rgb(od): return tf.clip_by_value(tf.exp(-od), 0.0, 1.0)

@tf.function
def tf_stain_jitter(img):
    od = rgb_to_od(img)
    alpha = tf.random.uniform([1, 1, 3], minval=0.8, maxval=1.2)
    beta  = tf.random.uniform([1, 1, 3], minval=-0.1, maxval=0.1)
    od_jittered = (od * alpha) + beta
    return od_to_rgb(od_jittered)

@tf.function
def augment_with_jitter(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.rot90(img, tf.random.uniform([], 0, 4, dtype=tf.int32))

    should_jitter = tf.random.uniform([]) < 0.8
    img = tf.cond(should_jitter, lambda: tf_stain_jitter(img), lambda: img)
    return tf.clip_by_value(img, 0.0, 1.0), label

@tf.function
def mixup(images_one, labels_one, images_two, labels_two, alpha=0.2):
    batch_size = tf.shape(images_one)[0]
    lam = tf.random.gamma(shape=[batch_size], alpha=alpha, beta=alpha)
    lam = lam / (lam + tf.random.gamma(shape=[batch_size], alpha=alpha, beta=alpha))
    lam = tf.reshape(lam, [-1, 1, 1, 1])

    images = lam * images_one + (1 - lam) * images_two

    lam_lbl = tf.reshape(lam, [-1])
    labels = lam_lbl * labels_one + (1 - lam_lbl) * labels_two

    return images, labels


# ==================================================================================
# SECTION 3: DATA PIPELINE
# ==================================================================================
def tissue_mask_simple(img, thresh=0.8): return tf.cast(tf.image.rgb_to_grayscale(img) < thresh, tf.float32)

REF_MU, REF_SD = None, None
def setup_macenko(df):
    global REF_MU, REF_SD
    print(f"[INFO] Setting up Macenko Reference...")
    ref_path, best_frac = None, -1.0
    for p in df["abs_path"].head(200):
        if not os.path.exists(p): continue
        img = tf.image.convert_image_dtype(tf.io.decode_png(tf.io.read_file(p), channels=3), tf.float32)
        img = tf.image.resize(img, IMG_SIZE)
        frac = tf.reduce_mean(tissue_mask_simple(img)).numpy()
        if frac > best_frac: best_frac, ref_path = frac, p
    if ref_path is None: ref_path = df["abs_path"].iloc[0]
    img = tf.image.resize(tf.image.convert_image_dtype(tf.io.decode_png(tf.io.read_file(ref_path), channels=3), tf.float32), IMG_SIZE)
    od, m = rgb_to_od(img), tissue_mask_simple(img)
    od_t = tf.boolean_mask(tf.reshape(od, [-1, 3]), tf.cast(tf.reshape(tf.concat([m]*3, -1), [-1, 3]), tf.bool))
    od_t = tf.reshape(od_t, [-1, 3])
    REF_MU = tf.constant(tf.reduce_mean(od_t, axis=0), dtype=tf.float32)
    REF_SD = tf.constant(tf.math.reduce_std(od_t, axis=0) + 1e-6, dtype=tf.float32)

def macenko_normalize(img):
    if REF_MU is None: return img
    od = rgb_to_od(img)
    od_t = tf.boolean_mask(tf.reshape(od, [-1, 3]), tf.cast(tf.reshape(tf.concat([tissue_mask_simple(img)]*3, -1), [-1, 3]), tf.bool))
    def _norm():
        norm = (od - tf.reduce_mean(od_t, axis=0)) / (tf.math.reduce_std(od_t, axis=0) + 1e-6)
        return od_to_rgb(norm * REF_SD + REF_MU)
    return tf.cond(tf.shape(od_t)[0] > 50, _norm, lambda: img)

def decode(path, label):
    file_bytes = tf.io.read_file(path)
    img = tf.image.convert_image_dtype(tf.io.decode_png(file_bytes, channels=3), tf.float32)
    img = tf.image.resize(img, IMG_SIZE)
    return macenko_normalize(img), tf.cast(label, tf.float32)


def get_ds(df, train=False, batch_size=16, use_mixup=False):
    ds = tf.data.Dataset.from_tensor_slices((df["abs_path"].values, df["label"].values))
    if train: ds = ds.shuffle(len(df), seed=SEED)
    ds = ds.map(decode, num_parallel_calls=AUTOTUNE)

    if train:
        ds = ds.map(augment_with_jitter, num_parallel_calls=AUTOTUNE)
        ds = ds.batch(batch_size, drop_remainder=True)

        if use_mixup:
            # ONLY apply MixUp if requested (Phase 2)
            ds_shuffled = ds.shuffle(100)
            ds = tf.data.Dataset.zip((ds, ds_shuffled))
            ds = ds.map(lambda d1, d2: mixup(d1[0], d1[1], d2[0], d2[1], alpha=MIXUP_ALPHA),
                        num_parallel_calls=AUTOTUNE)

        ds = ds.prefetch(AUTOTUNE)
    else:
        ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds


# ==================================================================================
# SECTION 4: UNCERTAINTY TTA & PLOTTING
# ==================================================================================
def predict_with_uncertainty_tta(model, img_batch):
    b_orig = img_batch
    b_flip = tf.image.flip_left_right(img_batch)
    b_rot1 = tf.image.rot90(img_batch, k=1)

    p_orig = model.predict(b_orig, verbose=0)
    p_flip = model.predict(b_flip, verbose=0)
    p_rot1 = model.predict(b_rot1, verbose=0)

    preds = np.hstack([p_orig, p_flip, p_rot1])
    mean_pred = np.mean(preds, axis=1)
    variance = np.var(preds, axis=1)

    final_pred = mean_pred * (1.0 - variance) + (0.5 * variance)
    return final_pred

def save_confusion_matrix(y_true, y_pred, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Benign', 'Malignant'], yticklabels=['Benign', 'Malignant'])
    plt.title(title)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ==================================================================================
# SECTION 5: MODEL BUILDER (RENAMED LAYERS FIX)
# ==================================================================================
def build_model():
    tf.keras.backend.clear_session()
    ultra = tf.keras.models.load_model(ULTRASOUND_MODEL_PATH, compile=False)
    ultra.trainable = False

    target = next((l.name for l in ultra.layers[::-1] if isinstance(l, tf.keras.layers.Dropout)), ultra.layers[-2].name)
    encoder = tf.keras.Model(ultra.input, ultra.get_layer(target).output)

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = encoder(inputs)

    # --- FIX: UNIQUE LAYER NAMES TO PREVENT H5 CRASH ---
    x = tf.keras.layers.BatchNormalization(name="Head_BN_1")(x)

    x = tf.keras.layers.Dense(256, kernel_regularizer=tf.keras.regularizers.l2(0.01), name="Head_Dense_1")(x)
    x = tf.keras.layers.LeakyReLU(alpha=0.1, name="Head_LReLU_1")(x)
    x = tf.keras.layers.Dropout(0.5, name="Head_Dropout_1")(x)

    x = tf.keras.layers.Dense(64, kernel_regularizer=tf.keras.regularizers.l2(0.01), name="Head_Dense_2")(x)
    x = tf.keras.layers.LeakyReLU(alpha=0.1, name="Head_LReLU_2")(x)
    x = tf.keras.layers.Dropout(0.5, name="Head_Dropout_2")(x)

    # Float32 output for stability
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", dtype='float32', name="Head_Output")(x)
    return tf.keras.Model(inputs, outputs), encoder

# --- MAIN ---
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus: tf.config.experimental.set_memory_growth(gpu, True)

df = pd.read_csv(FOLDS_CSV)
df["abs_path"] = df["filename"].apply(lambda x: str(Path(BREAKHIS_ROOT) / x))
df = df[df["abs_path"].apply(os.path.exists)].copy()
df["label"] = df["abs_path"].apply(lambda x: 0 if "benign" in x.replace("\\", "/").lower() else 1)
df["mag"] = df["abs_path"].apply(lambda x: "40X" if "/40x" in x.replace("\\", "/").lower() else "OTHER")
df["patient_id"] = df["abs_path"].apply(lambda x: x.split(os.sep)[-2] if x.split(os.sep)[-2] not in ["40X","100X","200X","400X"] else x.split(os.sep)[-3])

print(f"[INFO] Filtering for {TARGET_MAG}...")
df = df[df["mag"] == TARGET_MAG].copy().reset_index(drop=True)
print(f"[INFO] Dataset Labels: {df['label'].value_counts().to_dict()}")

setup_macenko(df)

patients = np.array(sorted(df["patient_id"].unique()))
train_cv_pats, test_pats = train_test_split(patients, test_size=0.15, random_state=SEED)
df_cv = df[df["patient_id"].isin(train_cv_pats)].copy().reset_index(drop=True)

gkf = GroupKFold(n_splits=N_FOLDS)
fold_results = []
print(f"[INFO] Saving results to: {OUTPUT_DIR}")

# ==================================================================================
# SECTION 5: MODEL & EXECUTION (WITH LIVE AUC PRINTING)
# ==================================================================================
for fold, (train_idx, val_idx) in enumerate(gkf.split(df_cv, groups=df_cv["patient_id"].values)):
    print(f"\n{'=' * 20} FOLD {fold + 1}/{N_FOLDS} {'=' * 20}")

    fold_train, fold_val = df_cv.iloc[train_idx], df_cv.iloc[val_idx]

    model, encoder = build_model()
    fold_dir = OUTPUT_DIR / f"fold_{fold + 1}"
    fold_dir.mkdir(exist_ok=True)

    # --- PHASE 1: CLEAN TRAINING (No MixUp) ---
    # Goal: Get Accuracy to 75%+ quickly
    print(f"[Phase 1] Training Head (Batch {BATCH_SIZE_PHASE1}, No MixUp)...")

    try:
        opt_p1 = tf.keras.optimizers.AdamW(learning_rate=LR_PHASE1, weight_decay=1e-4)
    except:
        opt_p1 = tf.keras.optimizers.Adam(learning_rate=LR_PHASE1)

    loss_fn = tf.keras.losses.BinaryFocalCrossentropy(gamma=2.0, from_logits=False)
    es_p1 = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

    model.compile(optimizer=opt_p1, loss=loss_fn, metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

    # NOTE: use_mixup=False here
    model.fit(get_ds(fold_train, True, BATCH_SIZE_PHASE1, use_mixup=False),
              validation_data=get_ds(fold_val, False, BATCH_SIZE_PHASE1),
              epochs=EPOCHS_PHASE1, callbacks=[es_p1], verbose=1)

    # --- PHASE 2: ROBUST TRAINING (With MixUp) ---
    # Goal: Generalize and hit 90%
    print(f"[Phase 2] Fine Tuning (Batch {BATCH_SIZE_PHASE2}, With MixUp)...")

    encoder.trainable = True
    for layer in encoder.layers[:-UNFREEZE_LAST_N]: layer.trainable = False
    for layer in encoder.layers[-UNFREEZE_LAST_N:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization): layer.trainable = False

    # Increased patience to let MixUp work
    es_p2 = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)

    decay_steps = (len(fold_train) // BATCH_SIZE_PHASE2) * EPOCHS_PHASE2
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(LR_PHASE2, decay_steps)

    try:
        opt_p2 = tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-4)
    except:
        opt_p2 = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    model.compile(optimizer=opt_p2, loss=loss_fn, metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

    # NOTE: use_mixup=True here
    model.fit(get_ds(fold_train, True, BATCH_SIZE_PHASE2, use_mixup=True),
              validation_data=get_ds(fold_val, False, BATCH_SIZE_PHASE2),
              epochs=EPOCHS_PHASE2, callbacks=[es_p2], verbose=1)

    # --- SAVE & EVALUATE ---
    print(f"[INFO] Saving Best Model for Fold {fold + 1}...")
    model.save(fold_dir / f"Final_Model_Fold_{fold + 1}", save_format='tf')

    print("[INFO] Running Uncertainty-Weighted TTA...")
    y_true, y_prob = [], []
    val_ds = get_ds(fold_val, False, BATCH_SIZE_PHASE2)
    for bx, by in val_ds:
        preds = predict_with_uncertainty_tta(model, bx)
        y_prob.extend(preds)
        y_true.extend(by.numpy().reshape(-1))

    y_true, y_prob = np.array(y_true), np.array(y_prob)
    acc = accuracy_score(y_true, (y_prob > 0.5).astype(int))
    auc_s = roc_auc_score(y_true, y_prob)

    print(f"\n[FOLD {fold + 1} FINAL] Acc: {acc:.4f} | AUC: {auc_s:.4f}")
    save_confusion_matrix(y_true, (y_prob > 0.5).astype(int), f"Fold {fold + 1} Matrix", fold_dir / "cm.png")
    fold_results.append({'Fold': fold + 1, 'Accuracy': acc, 'AUC': auc_s})

    tf.keras.backend.clear_session()

pd.DataFrame(fold_results).to_csv(OUTPUT_DIR / "summary.csv", index=False)