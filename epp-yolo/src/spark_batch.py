from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path


EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_RAIZ_PROYECTO = str(Path(__file__).resolve().parent.parent)


def leer_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inferencia EPP en batch distribuido con Apache Spark."
    )
    parser.add_argument(
        "--fuente", "--source", dest="fuente", required=True,
        help="Carpeta con imágenes a procesar en batch.",
    )
    parser.add_argument(
        "--modelo", "--model", dest="modelo", required=True,
        help="Ruta al modelo .pt entrenado.",
    )
    parser.add_argument(
        "--configuracion", "--config", dest="configuracion", default=None,
        help="Ruta al YAML de reglas EPP. Por defecto configs/reglas_epp.yaml.",
    )
    parser.add_argument(
        "--salida", "--output", dest="salida", default="outputs/batch",
        help="Carpeta donde se guardan los resultados.",
    )
    parser.add_argument(
        "--particiones", dest="particiones", type=int, default=None,
        help="Número de particiones Spark. Por defecto: núcleos * 2.",
    )
    parser.add_argument(
        "--parquet", dest="parquet", action="store_true",
        help="Guarda resultados también en Parquet además de JSON.",
    )
    parser.add_argument(
        "--dispositivo", "--device", dest="dispositivo", default="cpu",
        help="Dispositivo de inferencia: cpu, 0, 0,1, etc.",
    )
    parser.add_argument(
        "--tamano", "--imgsz", dest="tamano", type=int, default=416,
        help="Tamaño de imagen para inferencia.",
    )
    return parser.parse_args()


def _inferir_particion(
    iterador_rutas,
    ruta_modelo: str,
    ruta_configuracion: str | None,
    dispositivo: str,
    tamano: int,
    raiz_proyecto: str,
):
    import sys
    from pathlib import Path as _Path

    if raiz_proyecto not in sys.path:
        sys.path.insert(0, raiz_proyecto)

    from ultralytics import YOLO
    from src.configuracion import cargar_configuracion
    from src.detectar import detecciones_desde_resultado, evaluar_trabajadores

    modelo = YOLO(ruta_modelo)
    configuracion = cargar_configuracion(ruta_configuracion)

    resultados = []
    for ruta in iterador_rutas:
        try:
            pred = modelo.predict(
                source=ruta,
                conf=configuracion.umbrales.confianza,
                iou=configuracion.umbrales.iou,
                device=dispositivo,
                imgsz=tamano,
                verbose=False,
            )[0]
            detecciones = detecciones_desde_resultado(pred, configuracion)
            estados = evaluar_trabajadores(detecciones, configuracion)

            infracciones = [e for e in estados if e.epp_faltante]
            epp_faltante_union = sorted({epp for e in infracciones for epp in e.epp_faltante})

            resultados.append({
                "imagen": _Path(ruta).name,
                "trabajadores": len(estados),
                "infracciones": len(infracciones),
                "clases_detectadas": ",".join(sorted({d.etiqueta for d in detecciones})),
                "epp_faltante": ",".join(epp_faltante_union),
                "cumple_epp": len(infracciones) == 0,
                "error": "",
            })
        except Exception as exc:
            resultados.append({
                "imagen": _Path(ruta).name,
                "trabajadores": 0,
                "infracciones": 0,
                "clases_detectadas": "",
                "epp_faltante": "",
                "cumple_epp": False,
                "error": str(exc),
            })
    return iter(resultados)


def ejecutar_batch(
    rutas: list[str],
    ruta_modelo: str,
    ruta_configuracion: str | None,
    carpeta_salida: Path,
    num_particiones: int | None,
    guardar_parquet: bool,
    dispositivo: str,
    tamano: int,
) -> None:
    import os
    import sys
    from pyspark.sql import SparkSession

    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder
        .appName("EPP_Batch_Inference")
        .master("local[*]")
        .getOrCreate()
    )
    sc = spark.sparkContext

    n_particiones = num_particiones or sc.defaultParallelism * 2
    print(f"Procesando {len(rutas)} imágenes en {n_particiones} particiones...")

    rdd_rutas = sc.parallelize(rutas, numSlices=n_particiones)
    fn = functools.partial(
        _inferir_particion,
        ruta_modelo=ruta_modelo,
        ruta_configuracion=ruta_configuracion,
        dispositivo=dispositivo,
        tamano=tamano,
        raiz_proyecto=_RAIZ_PROYECTO,
    )

    inicio = time.time()
    resultados = rdd_rutas.mapPartitions(fn).collect()
    duracion = time.time() - inicio

    total = len(resultados)
    errores = sum(1 for r in resultados if r["error"])
    con_incumplimiento = sum(1 for r in resultados if not r["cumple_epp"] and not r["error"])
    procesadas = total - errores
    throughput = total / duracion if duracion > 0 else 0

    print(f"\nImágenes procesadas: {total}")
    print(f"Tiempo total:        {duracion:.2f}s")
    print(f"Throughput:          {throughput:.2f} img/s")
    print(f"Errores:             {errores}")
    print(f"Con incumplimiento:  {con_incumplimiento} de {procesadas} "
          f"({con_incumplimiento / max(1, procesadas) * 100:.1f}%)")

    carpeta_salida.mkdir(parents=True, exist_ok=True)
    ruta_json = carpeta_salida / "resultados_batch.json"
    ruta_json.write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nResultados JSON:     {ruta_json}")

    if guardar_parquet:
        df = spark.createDataFrame(resultados)
        ruta_parquet = str(carpeta_salida / "resultados_epp.parquet")
        df.write.mode("overwrite").parquet(ruta_parquet)
        print(f"Resultados Parquet:  {ruta_parquet}")

    spark.stop()


def main() -> None:
    argumentos = leer_argumentos()
    carpeta_fuente = Path(argumentos.fuente)

    if not carpeta_fuente.exists():
        raise FileNotFoundError(f"No existe la carpeta fuente: {carpeta_fuente}")

    rutas = sorted(
        str(p)
        for p in carpeta_fuente.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONES_IMAGEN
    )

    if not rutas:
        raise ValueError(f"No se encontraron imágenes en: {carpeta_fuente}")

    print(f"Imágenes encontradas: {len(rutas)}")

    ejecutar_batch(
        rutas=rutas,
        ruta_modelo=argumentos.modelo,
        ruta_configuracion=argumentos.configuracion,
        carpeta_salida=Path(argumentos.salida),
        num_particiones=argumentos.particiones,
        guardar_parquet=argumentos.parquet,
        dispositivo=argumentos.dispositivo,
        tamano=argumentos.tamano,
    )


if __name__ == "__main__":
    main()
