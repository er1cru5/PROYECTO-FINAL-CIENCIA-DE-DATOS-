import pandas as pd

df = pd.read_csv(r"C:\Users\erick\Downloads\Ejercicio1_spotify_history2.csv", encoding="utf-8-sig")

print("--- Antes de limpieza ---")
print(df.head())

def limpiar_booleanos(valor):
    if str(valor).lower() in ['true', 't']:
        return 1
    elif str(valor).lower() in ['false', 'f']:
        return 0
    return valor

for col in df.columns:
    df[col] = df[col].apply(limpiar_booleanos)

print("--- Después de limpieza ---")
print(df.head())

df.to_csv(r"C:\Users\erick\Downloads\Archivo_Spotify_Limpio_Erik_Cruz_AL03022028.csv", index=False, encoding="utf-8")

print("Archivo limpio guardado correctamente.")