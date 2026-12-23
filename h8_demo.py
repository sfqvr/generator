import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 42
T = 1000
SIGMAS = np.array([1.0, 0.2])  # канал 0 сильный, канал 1 слабый
T_ANOM = 500
SOURCE_CHANNEL = 1  # аномалия во втором (слабом) канале


def generate(k, seed=SEED):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(T, 2)) * SIGMAS
    x[T_ANOM, SOURCE_CHANNEL] += k * SIGMAS[SOURCE_CHANNEL]
    meta = {
        "seed": seed,
        "T": T,
        "sigmas": SIGMAS.tolist(),
        "event": {
            "type": "point",
            "t": T_ANOM,
            "source_channel": SOURCE_CHANNEL,
            "intensity_k_sigma": k,
            "abs_amplitude": float(k * SIGMAS[SOURCE_CHANNEL]),
        },
    }
    return x, meta


def score_agent(x):
    """Каждый канал нормируется на свой sigma, берём максимум по каналам."""
    return np.max(np.abs(x) / SIGMAS, axis=1)


def score_monolith(x):
    """Длина вектора в сырых единицах: сильный канал заглушает слабый."""
    return np.sqrt((x ** 2).sum(axis=1))


def rank_of_event(score):
    """Место момента T_ANOM по убыванию score (1 = самый подозрительный)."""
    return int((score > score[T_ANOM]).sum() + 1)


if __name__ == "__main__":
    # 1) Один пример с k=5 и график
    x, meta = generate(k=5)
    with open("h8_demo_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(x[:, 0], lw=0.6)
    axes[0].set_title("Канал 0 (сильный, sigma=1)")
    axes[1].plot(x[:, 1], lw=0.6, color="tab:orange")
    axes[1].axvline(T_ANOM, color="red", ls="--", lw=0.8)
    axes[1].set_title("Канал 1 (слабый, sigma=0.2): красная линия = вставленная аномалия")
    axes[2].plot(score_agent(x), lw=0.6, color="tab:green")
    axes[2].axvline(T_ANOM, color="red", ls="--", lw=0.8)
    axes[2].set_title(f"Score 'агента' (по каналам): место события = {rank_of_event(score_agent(x))}")
    axes[3].plot(score_monolith(x), lw=0.6, color="tab:purple")
    axes[3].axvline(T_ANOM, color="red", ls="--", lw=0.8)
    axes[3].set_title(f"Score 'монолита' (сырой вектор): место события = {rank_of_event(score_monolith(x))}")
    axes[3].set_xlabel("время t")
    plt.tight_layout()
    plt.savefig("h8_demo.png", dpi=120)

    # 2) Зависимость от амплитуды: усредняем по 50 seed
    print("k (в sigma слабого канала) | среднее место события: агент | монолит")
    for k in [1, 2, 3, 4, 5, 6, 8]:
        ra, rm = [], []
        for s in range(50):
            xs, _ = generate(k, seed=s)
            ra.append(rank_of_event(score_agent(xs)))
            rm.append(rank_of_event(score_monolith(xs)))
        print(f"k={k:>2}                       | {np.mean(ra):7.1f}      | {np.mean(rm):7.1f}")
