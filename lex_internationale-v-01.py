from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
from typing import Dict, List, Optional, Set, Tuple

try:
    import matplotlib.pyplot as plt
    import networkx as nx
    HAS_GRAPH_LIBS = True
except ImportError:
    HAS_GRAPH_LIBS = False


class TreatyStatus(str, Enum):
    DRAFT = "DRAFT"
    IN_EFFECT = "IN_EFFECT"
    SUSPENDED = "SUSPENDED"
    CANCELLED = "CANCELLED"


class ActionType(str, Enum):
    CREATE = "CREATE"
    SUSPEND = "SUSPEND"
    RETAKE = "RETAKE"
    CANCEL = "CANCEL"


@dataclass(frozen=True)
class UNMemberState:
    iso3: str
    name: str


@dataclass
class TreatyEvent:
    timestamp: datetime
    action: ActionType
    status_after: TreatyStatus
    actor_iso3: Optional[str]
    reason: str


@dataclass
class Treaty:
    treaty_id: str
    title: str
    un_resolution_ref: str
    signatories: Set[str]
    is_new_initiative: bool
    created_at: datetime
    status: TreatyStatus = TreatyStatus.DRAFT
    history: List[TreatyEvent] = field(default_factory=list)

    def record_event(
        self,
        action: ActionType,
        new_status: TreatyStatus,
        ts: datetime,
        actor_iso3: Optional[str],
        reason: str,
    ) -> None:
        self.status = new_status
        self.history.append(
            TreatyEvent(
                timestamp=ts,
                action=action,
                status_after=new_status,
                actor_iso3=actor_iso3,
                reason=reason,
            )
        )

    def status_at(self, moment: datetime) -> TreatyStatus:
        """Return treaty status as of a specific point-in-time timestamp."""
        if moment < self.created_at:
            return TreatyStatus.DRAFT
        current = TreatyStatus.DRAFT
        for ev in sorted(self.history, key=lambda e: e.timestamp):
            if ev.timestamp <= moment:
                current = ev.status_after
            else:
                break
        return current


# Official 193 UN Member States mapped to ISO 3166-1 alpha-3 codes
UN_MEMBER_STATES_ISO3: Dict[str, str] = {
    "AFG": "Afghanistan", "ALB": "Albania", "DZA": "Algeria", "AND": "Andorra",
    "AGO": "Angola", "ATG": "Antigua and Barbuda", "ARG": "Argentina", "ARM": "Armenia",
    "AUS": "Australia", "AUT": "Austria", "AZE": "Azerbaijan", "BHS": "Bahamas",
    "BHR": "Bahrain", "BGD": "Bangladesh", "BRB": "Barbados", "BLR": "Belarus",
    "BEL": "Belgium", "BLZ": "Belize", "BEN": "Benin", "BTN": "Bhutan",
    "BOL": "Bolivia (Plurinational State of)", "BIH": "Bosnia and Herzegovina",
    "BWA": "Botswana", "BRA": "Brazil", "BRN": "Brunei Darussalam", "BGR": "Bulgaria",
    "BFA": "Burkina Faso", "BDI": "Burundi", "CPV": "Cabo Verde", "KHM": "Cambodia",
    "CMR": "Cameroon", "CAN": "Canada", "CAF": "Central African Republic", "TCD": "Chad",
    "CHL": "Chile", "CHN": "China", "COL": "Colombia", "COM": "Comoros",
    "COG": "Congo", "CRI": "Costa Rica", "CIV": "Côte d'Ivoire", "HRV": "Croatia",
    "CUB": "Cuba", "CYP": "Cyprus", "CZE": "Czechia",
    "PRK": "Democratic People's Republic of Korea",
    "COD": "Democratic Republic of the Congo", "DNK": "Denmark", "DJI": "Djibouti",
    "DMA": "Dominica", "DOM": "Dominican Republic", "ECU": "Ecuador", "EGY": "Egypt",
    "SLV": "El Salvador", "GNQ": "Equatorial Guinea", "ERI": "Eritrea", "EST": "Estonia",
    "SWZ": "Eswatini", "ETH": "Ethiopia", "FJI": "Fiji", "FIN": "Finland",
    "FRA": "France", "GAB": "Gabon", "GMB": "Gambia", "GEO": "Georgia",
    "DEU": "Germany", "GHA": "Ghana", "GRC": "Greece", "GRD": "Grenada",
    "GTM": "Guatemala", "GIN": "Guinea", "GNB": "Guinea-Bissau", "GUY": "Guyana",
    "HTI": "Haiti", "HND": "Honduras", "HUN": "Hungary", "ISL": "Iceland",
    "IND": "India", "IDN": "Indonesia", "IRN": "Iran (Islamic Republic of)",
    "IRQ": "Iraq", "IRL": "Ireland", "ISR": "Israel", "ITA": "Italy",
    "JAM": "Jamaica", "JPN": "Japan", "JOR": "Jordan", "KAZ": "Kazakhstan",
    "KEN": "Kenya", "KIR": "Kiribati", "KWT": "Kuwait", "KGZ": "Kyrgyzstan",
    "LAO": "Lao People's Democratic Republic", "LVA": "Latvia", "LBN": "Lebanon",
    "LSO": "Lesotho", "LBR": "Liberia", "LBY": "Libya", "LIE": "Liechtenstein",
    "LTU": "Lithuania", "LUX": "Luxembourg", "MDG": "Madagascar", "MWI": "Malawi",
    "MYS": "Malaysia", "MDV": "Maldives", "MLI": "Mali", "MLT": "Malta",
    "MHL": "Marshall Islands", "MRT": "Mauritania", "MUS": "Mauritius", "MEX": "Mexico",
    "FSM": "Micronesia (Federated States of)", "MCO": "Monaco", "MNG": "Mongolia",
    "MNE": "Montenegro", "MAR": "Morocco", "MOZ": "Mozambique", "MMR": "Myanmar",
    "NAM": "Namibia", "NRU": "Nauru", "NPL": "Nepal", "NLD": "Netherlands (Kingdom of the)",
    "NZL": "New Zealand", "NIC": "Nicaragua", "NER": "Niger", "NGA": "Nigeria",
    "NOR": "Norway", "OMN": "Oman", "PAK": "Pakistan", "PLW": "Palau",
    "PAN": "Panama", "PNG": "Papua New Guinea", "PRY": "Paraguay", "PER": "Peru",
    "PHL": "Philippines", "POL": "Poland", "PRT": "Portugal", "QAT": "Qatar",
    "KOR": "Republic of Korea", "MDA": "Republic of Moldova", "ROU": "Romania",
    "RUS": "Russian Federation", "RWA": "Rwanda", "KNA": "Saint Kitts and Nevis",
    "LCA": "Saint Lucia", "VCT": "Saint Vincent and the Grenadines", "WSM": "Samoa",
    "SMR": "San Marino", "STP": "Sao Tome and Principe", "SAU": "Saudi Arabia",
    "SEN": "Senegal", "SRB": "Serbia", "SYC": "Seychelles", "SLE": "Sierra Leone",
    "SGP": "Singapore", "SVK": "Slovakia", "SVN": "Slovenia", "SLB": "Solomon Islands",
    "SOM": "Somalia", "ZAF": "South Africa", "SSD": "South Sudan", "ESP": "Spain",
    "LKA": "Sri Lanka", "SDN": "Sudan", "SUR": "Suriname", "SWE": "Sweden",
    "CHE": "Switzerland", "SYR": "Syrian Arab Republic", "TJK": "Tajikistan",
    "THA": "Thailand", "MKD": "North Macedonia", "TLS": "Timor-Leste", "TGO": "Togo",
    "TON": "Tonga", "TTO": "Trinidad and Tobago", "TUN": "Tunisia", "TUR": "Türkiye",
    "TKM": "Turkmenistan", "TUV": "Tuvalu", "UGA": "Uganda", "UKR": "Ukraine",
    "ARE": "United Arab Emirates", "GBR": "United Kingdom of Great Britain and Northern Ireland",
    "TZA": "United Republic of Tanzania", "USA": "United States of America",
    "URY": "Uruguay", "UZB": "Uzbekistan", "VUT": "Vanuatu",
    "VEN": "Venezuela (Bolivarian Republic of)", "VNM": "Viet Nam", "YEM": "Yemen",
    "ZMB": "Zambia", "ZWE": "Zimbabwe",
}


class LexInternationaleEngine:
    """Resilient treaty registry for UN Member States honoring sustainable peace resolutions."""

    def __init__(self, states: Optional[Dict[str, str]] = None) -> None:
        self.states: Dict[str, UNMemberState] = {
            code.upper(): UNMemberState(iso3=code.upper(), name=name)
            for code, name in (states or UN_MEMBER_STATES_ISO3).items()
        }
        self.treaties: Dict[str, Treaty] = {}

    @staticmethod
    def now() -> datetime:
        return datetime.now(timezone.utc)

    def normalize_and_validate_states(self, iso_codes: List[str]) -> Tuple[Set[str], List[str]]:
        """Return valid UN Member State ISO-3 codes and any invalid/non-UN codes encountered."""
        valid: Set[str] = set()
        rejected: List[str] = []
        for raw in iso_codes:
            code = (raw or "").strip().upper()
            if code in self.states:
                valid.add(code)
            else:
                rejected.append(raw)
        return valid, rejected

    def create_treaty(
        self,
        treaty_id: str,
        title: str,
        un_resolution_ref: str,
        signatory_iso3: List[str],
        *,
        is_new_initiative: bool = True,
        activate_immediately: bool = True,
        actor_iso3: Optional[str] = None,
        reason: str = "Adopted in alignment with UN sustainable peace & development mandate",
        timestamp: Optional[datetime] = None,
    ) -> Treaty:
        ts = timestamp or self.now()
        tid = treaty_id.strip().upper()
        if not tid or not title.strip() or not un_resolution_ref.strip():
            raise ValueError("treaty_id, title, and un_resolution_ref are required.")
        if tid in self.treaties:
            raise ValueError(f"Treaty '{tid}' already exists.")

        valid_states, rejected = self.normalize_and_validate_states(signatory_iso3)
        if not valid_states:
            raise ValueError(
                f"No valid UN Member State ISO-3 codes provided. Rejected: {rejected}"
            )

        actor = actor_iso3.strip().upper() if actor_iso3 else None
        if actor and actor not in self.states:
            raise ValueError(f"Actor '{actor_iso3}' is not a recognized UN Member State ISO-3 code.")

        initial_status = TreatyStatus.IN_EFFECT if activate_immediately else TreatyStatus.DRAFT
        treaty = Treaty(
            treaty_id=tid,
            title=title.strip(),
            un_resolution_ref=un_resolution_ref.strip(),
            signatories=valid_states,
            is_new_initiative=is_new_initiative,
            created_at=ts,
            status=initial_status,
        )
        treaty.record_event(
            action=ActionType.CREATE,
            new_status=initial_status,
            ts=ts,
            actor_iso3=actor,
            reason=f"{reason} (ignored non-UN/invalid codes: {rejected})" if rejected else reason,
        )
        self.treaties[tid] = treaty
        return treaty

    def suspend_treaty(
        self,
        treaty_id: str,
        reason: str,
        actor_iso3: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> Treaty:
        treaty = self._get_treaty(treaty_id)
        ts = timestamp or self.now()
        if treaty.status == TreatyStatus.CANCELLED:
            raise ValueError(f"Cannot suspend cancelled treaty '{treaty.treaty_id}'.")
        treaty.record_event(
            action=ActionType.SUSPEND,
            new_status=TreatyStatus.SUSPENDED,
            ts=ts,
            actor_iso3=actor_iso3.upper() if actor_iso3 else None,
            reason=reason,
        )
        return treaty

    def retake_treaty(
        self,
        treaty_id: str,
        reason: str = "Reinstated following peace compliance and UN resolution review",
        actor_iso3: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> Treaty:
        """Retake (resume/reinstate) a suspended or draft treaty back into effect."""
        treaty = self._get_treaty(treaty_id)
        ts = timestamp or self.now()
        if treaty.status == TreatyStatus.CANCELLED:
            raise ValueError(f"Cannot retake a cancelled treaty '{treaty.treaty_id}'; create a new treaty.")
        treaty.record_event(
            action=ActionType.RETAKE,
            new_status=TreatyStatus.IN_EFFECT,
            ts=ts,
            actor_iso3=actor_iso3.upper() if actor_iso3 else None,
            reason=reason,
        )
        return treaty

    def cancel_treaty(
        self,
        treaty_id: str,
        reason: str,
        actor_iso3: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> Treaty:
        treaty = self._get_treaty(treaty_id)
        ts = timestamp or self.now()
        treaty.record_event(
            action=ActionType.CANCEL,
            new_status=TreatyStatus.CANCELLED,
            ts=ts,
            actor_iso3=actor_iso3.upper() if actor_iso3 else None,
            reason=reason,
        )
        return treaty

    def _get_treaty(self, treaty_id: str) -> Treaty:
        tid = treaty_id.strip().upper()
        if tid not in self.treaties:
            raise KeyError(f"Treaty '{treaty_id}' not found.")
        return self.treaties[tid]

    def snapshot_now(self, moment: Optional[datetime] = None) -> dict:
        """Build a resilient point-in-time snapshot of the world and treaty statuses."""
        ts = moment or self.now()
        treaty_rows = []
        status_counts = {s.value: 0 for s in TreatyStatus}

        for tid, t in sorted(self.treaties.items()):
            st = t.status_at(ts)
            status_counts[st.value] += 1
            treaty_rows.append({
                "treaty_id": tid,
                "title": t.title,
                "un_resolution": t.un_resolution_ref,
                "horizon": "NEW" if t.is_new_initiative else "CURRENT",
                "status_now": st.value,
                "signatory_count": len(t.signatories),
                "signatories_iso3": sorted(t.signatories),
            })

        return {
            "now_utc": ts.isoformat(),
            "un_member_states_count": len(self.states),
            "treaty_status_counts": status_counts,
            "treaties": treaty_rows,
        }

    def render_graph_now(
        self,
        output_path: str = "lex_internationale_now.png",
        moment: Optional[datetime] = None,
    ) -> str:
        """Render a graph of treaties in effect and current treaty status at now()."""
        snap = self.snapshot_now(moment)
        lines = [
            f"=== LEX INTERNATIONALE | NOW(): {snap['now_utc']} ===",
            f"UN Member States Tracked (ISO-3): {snap['un_member_states_count']}",
            f"Status Summary: {snap['treaty_status_counts']}",
        ]
        for row in snap["treaties"]:
            marker = "[IN EFFECT]" if row["status_now"] == TreatyStatus.IN_EFFECT.value else f"[{row['status_now']}]"
            lines.append(
                f"  {marker} {row['treaty_id']} ({row['horizon']}) - {row['title']} "
                f"| UN Ref: {row['un_resolution']} | States ({row['signatory_count']}): {', '.join(row['signatories_iso3'])}"
            )
        summary_text = "\n".join(lines)

        if not HAS_GRAPH_LIBS or not snap["treaties"]:
            return summary_text

        graph = nx.Graph()
        color_map = {
            TreatyStatus.IN_EFFECT.value: "#2E7D32",
            TreatyStatus.SUSPENDED.value: "#ED6C02",
            TreatyStatus.CANCELLED.value: "#C62828",
            TreatyStatus.DRAFT.value: "#607D8B",
        }

        for row in snap["treaties"]:
            t_node = f"{row['treaty_id']}\n[{row['status_now']}]"
            graph.add_node(
                t_node,
                bipartite=0,
                color=color_map.get(row["status_now"], "#455A64"),
                size=1600,
            )
            for code in row["signatories_iso3"]:
                graph.add_node(code, bipartite=1, color="#1565C0", size=650)
                graph.add_edge(
                    t_node,
                    code,
                    style="solid" if row["status_now"] == TreatyStatus.IN_EFFECT.value else "dashed",
                )

        pos = nx.spring_layout(graph, seed=42, k=1.2)
        node_colors = [graph.nodes[n]["color"] for n in graph.nodes]
        node_sizes = [graph.nodes[n]["size"] for n in graph.nodes]
        solid_edges = [(u, v) for u, v, d in graph.edges(data=True) if d.get("style") == "solid"]
        dashed_edges = [(u, v) for u, v, d in graph.edges(data=True) if d.get("style") == "dashed"]

        plt.figure(figsize=(12, 8))
        nx.draw_networkx_edges(graph, pos, edgelist=solid_edges, width=2.0, alpha=0.85, edge_color="#2E7D32")
        nx.draw_networkx_edges(graph, pos, edgelist=dashed_edges, width=1.2, alpha=0.55, style="dashed", edge_color="#78909C")
        nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=node_sizes, alpha=0.95)
        nx.draw_networkx_labels(graph, pos, font_size=8, font_color="white", font_weight="bold")

        plt.title(f"Lex Internationale — Current Treaties & Status at now() ({snap['now_utc']})")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_path, dpi=180)
        plt.close()

        return f"{summary_text}\nGraph saved to: {output_path}"


if __name__ == "__main__":
    engine = LexInternationaleEngine()

    # 1. Create current and new treaties anchored to UN sustainable peace & development resolutions
    engine.create_treaty(
        treaty_id="LEX-PEACE-01",
        title="Sustaining Peace & Conflict Prevention Accord",
        un_resolution_ref="GA/RES/70/262 & SC/RES/2282",
        signatory_iso3=["KEN", "DEU", "BRA", "JPN", "IND", "INVALID_CODE"],
        is_new_initiative=False,
    )
    engine.create_treaty(
        treaty_id="LEX-DEV-02",
        title="Durable Peace Through Sustainable Development Pact",
        un_resolution_ref="A/RES/80/267",
        signatory_iso3=["ETH", "NGA", "ZAF", "FRA", "CAN"],
        is_new_initiative=True,
    )

    # 2. Suspend, then retake (reinstate), and cancel another treaty
    engine.suspend_treaty("LEX-DEV-02", reason="Temporary humanitarian verification hold", actor_iso3="ETH")
    engine.retake_treaty("LEX-DEV-02", reason="Verification completed; peace development restored", actor_iso3="ETH")

    engine.create_treaty(
        treaty_id="LEX-TEMP-03",
        title="Interim Regional Corridor Protocol",
        un_resolution_ref="A/RES/75/201",
        signatory_iso3=["COL", "PER", "CHL"],
        is_new_initiative=True,
    )
    engine.cancel_treaty("LEX-TEMP-03", reason="Superseded by permanent multilateral accord", actor_iso3="COL")

    # 3. Display current now() snapshot and graph
    print(engine.render_graph_now("lex_internationale_now.png"))
    print(json.dumps(engine.snapshot_now()["treaty_status_counts"], indent=2))
	
	