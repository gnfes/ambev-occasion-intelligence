import { api } from "../api";
import { Erro, useCarregar } from "../componentes";
import { fmt } from "../rotulos";

// A parte técnica, curta: de onde vem o score e como ele foi validado.
export default function Modelo() {
  const { dados, erro } = useCarregar(api.modelo, []);
  if (erro) return <Erro mensagem={erro} />;
  if (!dados) return <p className="carregando">Carregando…</p>;
  const v = dados.validacao_temporal;
  return (
    <div>
      <header className="cabeca">
        <h1 className="display">Como funciona</h1>
        <p>
          Por trás de cada tela está o mesmo motor: um modelo que estima a chance da ocasião de pizza com refrigerante e
          regras documentadas que transformam essa chance em ação.
        </p>
      </header>
      <div className="passos" style={{ marginBottom: 18 }}>
        <div className="cartao">
          <h3>1. Dados públicos</h3>
          <p>{dados.treino}. Microdados de consumo do IBGE, sem dado de cliente.</p>
        </div>
        <div className="cartao">
          <h3>2. Occasion Score</h3>
          <p>
            {dados.algoritmo[0].toUpperCase() + dados.algoritmo.slice(1)}. O score é o percentil da chance entre todos os
            turnos de 2017-18.
          </p>
        </div>
        <div className="cartao">
          <h3>3. Decision engine</h3>
          <p>Sete regras aprovadas escolhem a ação (awareness, conversão, canal ou criar frequência) e montam o plano.</p>
        </div>
        <div className="cartao">
          <h3>4. Camadas de produto</h3>
          <p>Mapa (Censo 2022 + CNPJ), Trend Radar (Google Trends, feriados e clima) e o chat com o Gemini.</p>
        </div>
      </div>
      {v?.modelo && v?.baseline && (
        <div className="cartao">
          <p className="rotulo">
            Validação no tempo: treino na {v.treino}, teste na {v.teste}
          </p>
          <div className="numeros" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))" }}>
            <div>
              <b>{fmt(v.modelo.lift_top10, 1)}×</b>
              <span>a taxa média de ocasiões nos 10% de maior score (base {fmt(v.baseline.lift_top10, 1)}×)</span>
            </div>
            <div>
              <b>{fmt(v.modelo.recall_top10 * 100, 0)}%</b>
              <span>das ocasiões caem nesses 10%</span>
            </div>
            <div>
              <b>{fmt(v.modelo.roc_auc, 2)}</b>
              <span>ROC-AUC (base {fmt(v.baseline.roc_auc, 2)})</span>
            </div>
          </div>
          <p className="nota" style={{ margin: 0 }}>
            Modelo {dados.versao}. {dados.limitacoes?.[0]}
          </p>
        </div>
      )}
    </div>
  );
}
