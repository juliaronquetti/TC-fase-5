from pathlib import Path
import unittest

import pandas as pd

from src.modelo_risco import (
    ErroEntradaModelo,
    FEATURES,
    carregar_artefato,
    criar_modelo_csv,
    prever_dataframe,
)


RAIZ = Path(__file__).resolve().parents[1]


class ModeloRiscoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artefato = carregar_artefato(
            RAIZ / "modelos" / "modelo_risco_defasagem.joblib"
        )

    def test_previsao_individual_gera_probabilidade_valida(self):
        entrada = criar_modelo_csv()
        resultado = prever_dataframe(entrada, self.artefato)

        self.assertEqual(len(resultado), 1)
        self.assertGreaterEqual(resultado.loc[0, "probabilidade_risco"], 0)
        self.assertLessEqual(resultado.loc[0, "probabilidade_risco"], 1)
        self.assertIn(
            resultado.loc[0, "faixa_risco"],
            {"Baixo", "Atenção", "Alto", "Crítico"},
        )

    def test_alias_defasagem_eh_aceito(self):
        entrada = criar_modelo_csv().rename(
            columns={"defasagem_atual": "defasagem"}
        )
        resultado = prever_dataframe(entrada, self.artefato)
        self.assertIn("defasagem_atual", resultado.columns)

    def test_coluna_ausente_gera_erro_legivel(self):
        entrada = criar_modelo_csv().drop(columns=[FEATURES[0]])
        with self.assertRaises(ErroEntradaModelo):
            prever_dataframe(entrada, self.artefato)

    def test_colunas_extras_sao_preservadas(self):
        entrada = criar_modelo_csv()
        resultado = prever_dataframe(entrada, self.artefato)
        self.assertEqual(resultado.loc[0, "id_aluno"], "exemplo_001")


if __name__ == "__main__":
    unittest.main()
