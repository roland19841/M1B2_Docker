import matplotlib.pyplot as plt

def print_data(dico, exp_name="exp 1"):
    mse = dico["MSE"]
    mae = dico["MAE"]
    r2 = dico["R²"]
    print(f'{exp_name:=^60}')
    print(f"MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
    print("="*60)


def draw_loss(history):
    """
    Trace les courbes loss / val_loss et renvoie la figure
    pour un usage compatible MLflow.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(history.history["loss"], label="Train Loss")

    if "val_loss" in history.history:
        ax.plot(history.history["val_loss"], label="Validation Loss", linestyle="--")

    ax.set_title("Courbes de Loss et Val Loss")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss (MSE)")
    ax.grid(True)
    ax.legend()

    return fig  # <-- ESSENTIEL