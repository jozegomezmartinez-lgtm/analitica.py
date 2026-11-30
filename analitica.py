import io
import unittest
from abc import ABC, abstractmethod
from flask import Flask, Response

app = Flask(__name__)


# ==============================================================================
# 1. PATRÓN CREACIONAL: SINGLETON (Configuración única del motor de procesamiento)
# ==============================================================================
class MotorConfigSingleton:
    _instancia = None

    def __new__(cls, entorno="CC2-PRODUCCION", precision=2):
        if cls._instancia is None:
            cls._instancia = super().__new__(cls)
            cls._instancia.entorno = entorno
            cls._instancia.precision = precision
        return cls._instancia


# ==============================================================================
# 2. PATRÓN DE COMPORTAMIENTO: STRATEGY (Reglas intercambiables de evaluación)
# ==============================================================================
class EstrategiaEvaluacion(ABC):
    @abstractmethod
    def calcular_indice(self, valores):
        pass


class EstrategiaPromedioSimple(EstrategiaEvaluacion):
    def calcular_indice(self, valores):
        if not valores:
            return 0.0
        return sum(valores) / len(valores)


class EstrategiaPonderada(EstrategiaEvaluacion):
    """Aplica peso 50% al último registro y 50% al promedio de los anteriores."""
    def calcular_indice(self, valores):
        if not valores:
            return 0.0
        if len(valores) == 1:
            return float(valores[0])
        anteriores = sum(valores[:-1]) / len(valores[:-1])
        return (anteriores * 0.5) + (valores[-1] * 0.5)


# ==============================================================================
# 3. MOTOR TABULAR Y VECTORIZADO LIGERO (Analogía numpy / pandas / PySpark)
# ==============================================================================
class DataFrameLigero:
    """
    Simula operaciones de selección, filtrado (transformaciones tipo PySpark/pandas)
    y agregación vectorizada (tipo numpy) sin saturar equipos de 2 GB de RAM.
    """
    def __init__(self, filas):
        self.filas = [dict(f) for f in filas]

    def filter_by(self, predicado):
        return DataFrameLigero([f for f in self.filas if predicado(f)])

    def with_column(self, nombre_col, funcion_fila):
        nuevas = []
        for f in self.filas:
            copia = dict(f)
            copia[nombre_col] = funcion_fila(copia)
            nuevas.append(copia)
        return DataFrameLigero(nuevas)

    def vector_columna(self, nombre_col):
        return [float(f[nombre_col]) for f in self.filas if nombre_col in f]

    def collect(self):
        return self.filas


class ProcesadorAnalitico:
    def __init__(self, estrategia: EstrategiaEvaluacion):
        self.config = MotorConfigSingleton()
        self.estrategia = estrategia

    def procesar_lote(self, registros, umbral_minimo=70.0):
        df = DataFrameLigero(registros)
        resultado = (
            df.with_column(
                "indice",
                lambda r: round(self.estrategia.calcular_indice(r["metricas"]), self.config.precision)
            )
            .filter_by(lambda r: r["indice"] >= umbral_minimo)
            .collect()
        )
        return resultado


# ==============================================================================
# 4. PRUEBAS UNITARIAS AUTOMATIZADAS (unittest)
# ==============================================================================
class TestArquitecturaPython(unittest.TestCase):

    def setUp(self):
        self.datos_prueba = [
            {"id": "EQ-01", "area": "Redes", "metricas": [80, 85, 90]},
            {"id": "EQ-02", "area": "Soporte", "metricas": [60, 62, 65]},
            {"id": "EQ-03", "area": "Desarrollo", "metricas": [70, 75, 95]},
        ]

    def test_patron_singleton_misma_instancia(self):
        c1 = MotorConfigSingleton("AULA-9", 2)
        c2 = MotorConfigSingleton("OTRO-ENTORNO", 4)
        self.assertIs(c1, c2)
        self.assertEqual(c1.precision, 2)

    def test_estrategia_promedio_simple_y_filtrado(self):
        procesador = ProcesadorAnalitico(EstrategiaPromedioSimple())
        salida = procesador.procesar_lote(self.datos_prueba, umbral_minimo=80.0)
        self.assertEqual(len(salida), 2)
        self.assertEqual(salida[0]["id"], "EQ-01")
        self.assertAlmostEqual(salida[0]["indice"], 85.0)
        self.assertEqual(salida[1]["id"], "EQ-03")
        self.assertAlmostEqual(salida[1]["indice"], 80.0)

    def test_estrategia_ponderada(self):
        procesador = ProcesadorAnalitico(EstrategiaPonderada())
        salida = procesador.procesar_lote(self.datos_prueba, umbral_minimo=80.0)
        ids = [r["id"] for r in salida]
        self.assertIn("EQ-03", ids)
        eq03 = [r for r in salida if r["id"] == "EQ-03"][0]
        self.assertAlmostEqual(eq03["indice"], 83.75)

    def test_lista_vacia_no_falla(self):
        estrategia = EstrategiaPonderada()
        self.assertEqual(estrategia.calcular_indice([]), 0.0)

    def test_vectorizacion_columna(self):
        df = DataFrameLigero([{"v": 10}, {"v": 20}, {"v": 30}])
        self.assertEqual(df.vector_columna("v"), [10.0, 20.0, 30.0])


def ejecutar_pruebas_texto():
    buffer = io.StringIO()
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestArquitecturaPython)
    runner = unittest.TextTestRunner(stream=buffer, verbosity=2)
    runner.run(suite)
    return buffer.getvalue()


# ==============================================================================
# 5. RUTA WEB FLASK PARA PYTHONANYWHERE
# ==============================================================================
@app.route("/")
def inicio():
    salida_tests = ejecutar_pruebas_texto()
    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <title>DevToolkit - Pruebas Unitarias y Patrones</title>
</head>
<body style="font-family: monospace; padding: 20px;">
    <h2>DevToolkit — Singleton + Strategy + DataFrameLigero + unittest</h2>
    <pre>{salida_tests}</pre>
</body>
</html>"""
    return Response(html, mimetype="text/html")


if __name__ == "__main__":
    print("=== EJECUTANDO SUITE DE PRUEBAS UNITARIAS (CC2) ===")
    unittest.main(verbosity=2)
