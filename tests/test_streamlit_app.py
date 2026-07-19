from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


RAIZ = Path(__file__).resolve().parents[1]


class StreamlitSmokeTest(unittest.TestCase):
    def test_app_abre_sem_excecoes(self):
        app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=30)
        app.run()
        self.assertEqual(list(app.exception), [])
        self.assertGreaterEqual(len(app.tabs), 3)

    def test_avaliacao_individual_calcula_resultado(self):
        app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=30)
        app.run()
        app.button[0].click().run()

        self.assertEqual(list(app.exception), [])
        self.assertIn("ultima_entrada", app.session_state.filtered_state)
        self.assertTrue(any(metrica.label == "Alerta" for metrica in app.metric))
        self.assertEqual(len(app.get("progress")), 1)

    def test_base_demo_gera_fila_priorizada(self):
        app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=40)
        app.run()
        app.checkbox[0].set_value(True).run()

        self.assertEqual(list(app.exception), [])
        metricas = {metrica.label: metrica.value for metrica in app.metric}
        self.assertEqual(metricas["Alunos pontuados"], "1,156")
        self.assertIn("Alertas", metricas)


if __name__ == "__main__":
    unittest.main()
