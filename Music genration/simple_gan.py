
"""
WGAN for music generation in piano-roll format, with MIDI file input .
Data : MIDI files in piano_data folder 10k
Requirements: pip install tensorflow pretty_midi numpy matplotlib
"""

import os
import glob
import math
import random
import numpy as np
import pretty_midi as pm
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt


#configuration
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

DATA_DIR = "piano_data"
OUT_DIR = "out_music"
os.makedirs(OUT_DIR, exist_ok=True)

# pianoroll matrix dimensions
NOTES = 88        # A0..C8 
TIMESTEPS = 128   # frames 
FS = 8            # frames/second 

# model config
LATENT_DIM = 256
BATCH_SIZE = 32
EPOCHS = 100             
STEPS_PER_EPOCH = 500    # steps per epoch
N_CRITIC = 5    # critic updates 
LR_G = 1e-4
LR_D = 1e-4
GP_WEIGHT = 10.0    # gradient penalty 
EMA_DECAY = 0.999
CHECKPOINT_EVERY = 500   
SAMPLE_EVERY = 500       

# augmentation
PITCH_SHIFT_SEMITONES = 5     
TIME_SHIFT_FRAMES = 16         
THRESH = 0.1                  
A0_MIDI = 21  


# pre-traitement MIDI to matrix piano roll 
def midi_to_pianoroll(path):
    try:
        midi = pm.PrettyMIDI(path)
        # Sum over all instruments
        pr_full = midi.get_piano_roll(fs=FS) 
        piano_end = A0_MIDI + NOTES  

        if pr_full.shape[0] < piano_end:
            pad_notes = piano_end - pr_full.shape[0]
            pr_full = np.pad(pr_full, ((0, pad_notes), (0, 0)), mode="constant")

        pr = pr_full[A0_MIDI:piano_end, :]  

        if pr.shape[1] < TIMESTEPS:
            pr = np.pad(pr, ((0, 0), (0, TIMESTEPS - pr.shape[1])), mode="constant")
        elif pr.shape[1] > TIMESTEPS:
            start = np.random.randint(0, pr.shape[1] - TIMESTEPS + 1)
            pr = pr[:, start:start + TIMESTEPS]

        pr = np.clip(pr, 0, 127) / 127.0
        pr = np.where(pr > THRESH, pr, 0.0).astype("float32")
        return pr
    
    except Exception as e:
        print(f"[midi_to_pianoroll] {path}: {e}")
        return None


# in case training data didn't load correctly 
def create_synthetic_dataset(n=200):
    patterns = []
    for _ in range(n):
        p = np.zeros((NOTES, TIMESTEPS), dtype=np.float32)
      
        for t in range(0, TIMESTEPS, 16):
            root = np.random.randint(28, 52)
            for iv in [0, 4, 7, 12]:
                nidx = root + iv
                if 0 <= nidx < NOTES:
                    p[nidx, t:t+8] = np.random.uniform(0.5, 1.0)
        
        center = np.random.randint(50, 70)
        for t in range(TIMESTEPS):
            if np.random.rand() < 0.25:
                nidx = np.clip(center + np.random.randint(-9, 10), 0, NOTES-1)
                p[nidx, t] = np.random.uniform(0.6, 1.0)
        patterns.append(p)
    return np.stack(patterns, 0)


def load_dataset():
    midi_paths = glob.glob(os.path.join(DATA_DIR, "**/*.mid*"), recursive=True)
    if not midi_paths:
        print("No MIDI files found. Using synthetic dataset.")
        X = create_synthetic_dataset()
        return X

    X = []
    for i, pth in enumerate(midi_paths, 1):
        if i % 20 == 0:
            print(f"Reading {i}/{len(midi_paths)}")
        pr = midi_to_pianoroll(pth)
        if pr is not None and pr.sum() > 0:
            X.append(pr)

    if not X:
        print("All MIDI failed or empty. Using synthetic dataset.")
        X = create_synthetic_dataset()
    else:
        X = np.stack(X, 0)

    print(f"Dataset: {X.shape}")
    return X

# augmentation
def tf_augment(pr):
    # pitch shift
    if PITCH_SHIFT_SEMITONES > 0:
        s = tf.random.uniform([], -PITCH_SHIFT_SEMITONES, PITCH_SHIFT_SEMITONES + 1, dtype=tf.int32)
        pr = tf.roll(pr, shift=s, axis=0)
      
        def zero_edges(x, s):
            s_int = tf.cast(s, tf.int32)
            def pos():
                mask = tf.concat([tf.zeros((s_int, TIMESTEPS)), tf.ones((NOTES - s_int, TIMESTEPS))], axis=0)
                return x * mask
            def neg():
                s_abs = -s_int
                mask = tf.concat([tf.ones((NOTES - s_abs, TIMESTEPS)), tf.zeros((s_abs, TIMESTEPS))], axis=0)
                return x * mask
            return tf.cond(s_int >= 0, pos, neg)
        pr = zero_edges(pr, s)

    # time shift
    if TIME_SHIFT_FRAMES > 0:
        t = tf.random.uniform([], -TIME_SHIFT_FRAMES, TIME_SHIFT_FRAMES + 1, dtype=tf.int32)
        pr = tf.roll(pr, shift=t, axis=1)
        
        def zero_time_edges(x, t):
            t_int = tf.cast(t, tf.int32)
            def pos():
                mask = tf.concat([tf.zeros((NOTES, t_int)), tf.ones((NOTES, TIMESTEPS - t_int))], axis=1)
                return x * mask
            def neg():
                t_abs = -t_int
                mask = tf.concat([tf.ones((NOTES, TIMESTEPS - t_abs)), tf.zeros((NOTES, t_abs))], axis=1)
                return x * mask
            return tf.cond(t_int >= 0, pos, neg)
        pr = zero_time_edges(pr, t)

    amp = tf.random.uniform([], 0.9, 1.1)
    pr = tf.clip_by_value(pr * amp, 0.0, 1.0)
    return pr


def make_dataset(X, batch_size, augment=True):
    ds = tf.data.Dataset.from_tensor_slices(X.astype(np.float32))
    if augment:
        ds = ds.map(lambda x: tf_augment(x), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.cache().shuffle(8192, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    return ds


# models 
def build_generator():
    z = layers.Input(shape=(LATENT_DIM,), name="z")
    h0, w0 = NOTES // 8, TIMESTEPS // 8  
    x = layers.Dense(h0 * w0 * 256, use_bias=False)(z)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Reshape((h0, w0, 256))(x)

    def up(x, ch):
        x = layers.Conv2DTranspose(ch, 5, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)
        return x

    x = up(x, 128)  # 22x32
    x = up(x, 64)   # 44x64
    x = up(x, 32)   # 88x128

    x = layers.Conv2D(1, 5, padding="same", activation="sigmoid")(x) 
    out = layers.Reshape((NOTES, TIMESTEPS))(x)
    return keras.Model(z, out, name="Generator")

def build_critic():
    x_in = layers.Input(shape=(NOTES, TIMESTEPS), name="roll")
    x = layers.Reshape((NOTES, TIMESTEPS, 1))(x_in)

    def down(x, ch, dropout=0.25):
        x = layers.Conv2D(ch, 5, strides=2, padding="same")(x)
        x = layers.LeakyReLU(0.2)(x)
        x = layers.Dropout(dropout)(x)
        return x

    x = down(x, 32)
    x = down(x, 64)
    x = down(x, 128)
    x = down(x, 256)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256)(x)
    x = layers.LeakyReLU(0.2)(x)
    out = layers.Dense(1, activation=None)(x)  # score
    return keras.Model(x_in, out, name="Critic")


# for training 
class EMA:
    def __init__(self, model, decay=EMA_DECAY):
        self.shadow = [w.numpy() for w in model.weights]
        self.decay = decay
        self.model = model

    def update(self):
        for i, w in enumerate(self.model.weights):
            self.shadow[i] = self.decay * self.shadow[i] + (1.0 - self.decay) * w.numpy()

    def apply_to(self, target_model):
        for sw, tw in zip(self.shadow, target_model.weights):
            tw.assign(sw)

# gradient penalty 
def gradient_penalty(critic, real, fake):
    batch = tf.shape(real)[0]
    alpha = tf.random.uniform([batch, 1, 1], 0.0, 1.0)
    inter = real * alpha + fake * (1 - alpha)
    with tf.GradientTape() as gp_tape:
        gp_tape.watch(inter)
        pred = critic(inter, training=True)
    grads = gp_tape.gradient(pred, inter)
    grads = tf.reshape(grads, [batch, -1])
    norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=1) + 1e-12)
    gp = tf.reduce_mean(tf.square(norm - 1.0))
    return gp

@tf.function
def train_critic_step(G, D, opt_d, real_batch, gp_weight):
    z = tf.random.normal((tf.shape(real_batch)[0], LATENT_DIM))
    with tf.GradientTape() as tape:
        fake = G(z, training=True)
        d_real = D(real_batch, training=True)
        d_fake = D(fake, training=True)
        gp = gradient_penalty(D, real_batch, fake)
        loss_d = tf.reduce_mean(d_fake) - tf.reduce_mean(d_real) + gp_weight * gp
    grads = tape.gradient(loss_d, D.trainable_variables)
    opt_d.apply_gradients(zip(grads, D.trainable_variables))
    return loss_d, tf.reduce_mean(d_real), tf.reduce_mean(d_fake), gp

@tf.function
def train_generator_step(G, D, opt_g):
    z = tf.random.normal((BATCH_SIZE, LATENT_DIM))
    with tf.GradientTape() as tape:
        fake = G(z, training=True)
        d_fake = D(fake, training=True)
        loss_g = -tf.reduce_mean(d_fake)
    grads = tape.gradient(loss_g, G.trainable_variables)
    opt_g.apply_gradients(zip(grads, G.trainable_variables))
    return loss_g


# save generated piano roll as midi file
def save_music_sample(piano_roll, filename):
    try:
        midi = pm.PrettyMIDI()
        inst = pm.Instrument(program=0)
       
        pr = np.array(piano_roll, dtype=np.float32)
        active = pr > 0.3

        for pitch in range(pr.shape[0]):
            row = active[pitch]
            if not row.any():
                continue
            edges = np.diff(row.astype(np.int8))
            starts = np.where(edges == 1)[0] + 1
            ends = np.where(edges == -1)[0] + 1
            if row[0]:
                starts = np.r_[0, starts]
            if row[-1]:
                ends = np.r_[ends, len(row)]

            for s, e in zip(starts, ends):
                if e <= s:
                    continue
                v = int(np.clip(np.mean(pr[pitch, s:e]) * 127, 30, 127))
                note = pm.Note(
                    velocity=v,
                    pitch=int(pitch + A0_MIDI),
                    start=float(s) / FS,
                    end=float(e) / FS
                )
                inst.notes.append(note)

        midi.instruments.append(inst)
        out_path = os.path.join(OUT_DIR, filename)
        midi.write(out_path)
        print(f"[MIDI] Saved {out_path}")
    except Exception as e:
        print(f"[MIDI] Error: {e}")


# saving midi files 
def save_samples(G, step, n=4, use_ema=None):
    gen = G
    if use_ema is not None:
        G_tmp = build_generator()
        use_ema.apply_to(G_tmp)
        gen = G_tmp
    z = np.random.normal(size=(n, LATENT_DIM)).astype(np.float32)
    rolls = gen.predict(z, verbose=0)
    for i, roll in enumerate(rolls):
        save_music_sample(roll, f"sample_step_{step:07d}_{i}.mid")


# training loop 
def train():
    X = load_dataset()
    ds = make_dataset(X, BATCH_SIZE, augment=True)

    G = build_generator()
    D = build_critic()
    G_ema = EMA(G, decay=EMA_DECAY)

    opt_g = keras.optimizers.Adam(LR_G, beta_1=0.0, beta_2=0.99)
    opt_d = keras.optimizers.Adam(LR_D, beta_1=0.0, beta_2=0.99)

    ckpt = tf.train.Checkpoint(G=G, D=D, opt_g=opt_g, opt_d=opt_d)
    ckpt_mgr = tf.train.CheckpointManager(ckpt, os.path.join(OUT_DIR, "ckpts"), max_to_keep=5)
    if ckpt_mgr.latest_checkpoint:
        ckpt.restore(ckpt_mgr.latest_checkpoint)
        print(f"Restored from {ckpt_mgr.latest_checkpoint}")

    d_losses, g_losses = [], []
    step = 0

    for epoch in range(EPOCHS):
        for batch in ds.take(STEPS_PER_EPOCH):
            # multiple critic steps
            for _ in range(N_CRITIC):
                d_loss, d_real, d_fake, gp = train_critic_step(G, D, opt_d, batch, GP_WEIGHT)

            # one generator step
            g_loss = train_generator_step(G, D, opt_g)
            G_ema.update()

            # logging
            if step % 20 == 0:
                d_losses.append(float(d_loss.numpy()))
                g_losses.append(float(g_loss.numpy()))
                print(f"step {step:6d} | D: {d_loss.numpy():.4f} "
                      f"(real {d_real.numpy():.3f}, fake {d_fake.numpy():.3f}, gp {gp.numpy():.3f}) "
                      f"| G: {g_loss.numpy():.4f}")

            if step % SAMPLE_EVERY == 0 and step > 0:
                save_samples(G, step, n=4, use_ema=G_ema)

            if step % CHECKPOINT_EVERY == 0 and step > 0:
                path = ckpt_mgr.save()
                print(f"[ckpt] saved {path}")

            step += 1

    G.save(os.path.join(OUT_DIR, "generator.keras"))
    D.save(os.path.join(OUT_DIR, "critic.keras"))
    save_samples(G, step, n=8, use_ema=G_ema)

    # ploting losses
    plt.figure(figsize=(10,4))
    plt.plot(d_losses, label="D loss")
    plt.plot(g_losses, label="G loss")
    plt.legend(); plt.xlabel("log steps"); plt.ylabel("loss")
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "training_losses.png")
    plt.savefig(fig_path, dpi=150)
    print(f"[plot] saved {fig_path}")


if __name__ == "__main__":
    print("Starting WGAN piano generator.")
    train()
