# Commons 19 – Lauf 3: gemeinsame Wechsel von fünf bis acht Spins

## Auftrag, Methoden und Ergebnis

Ausgangspunkt war exakt die 451er-Folge aus Lauf 2 (Energie 16 133; SHA-256 der Eingabedatei im Ergebnis). Keine externe Spinfolge, keine Veröffentlichung. Vergleichswert 12 625 aus dem [Commons-Eintrag](https://openrsi.foundation/openrsi-physics/#task-labs-bernasconi); dies ist kein Nachweis des globalen Minimums. Die Suche erreichte keinen neuen Bestwert. Das Resultat mit Energie 16 133 und Merit-Faktor 6,30388024546 ist dieselbe Folge wie zuvor. Die lokale Prüfung ist kein offizielles Benchmark-Urteil.

1. **Direkte Nachbarschaftssuche.** Eine Beam-Suche mit Breite 4 096 hat vielversprechende Fünfer-, Sechser-, Siebener- und Achtergruppen aufgebaut. Kurze Präfixe dienen nur als Rechenhilfen und sind keine übernommenen Suchzüge. Direkt von der Ausgangsfolge aus wurden Energien 17 369, 17 637, 18 033 bzw. 18 201 gefunden; **nur die erste** ist als Minimum über ihre gesamte Gruppengröße bewiesen. Alle vier Zeugen wurden unabhängig mit Ganzzahlkorrelation und XOR/Popcount geprüft.
2. **Suchketten.** 16 Ketten zu je 40 Schritten, 160 übernommene Züge für jede Größe. Kurze Sperrfristen und gelegentlich erzwungene Positionen diversifizieren die Gruppen. Jeder tatsächliche Übergang hatte exakt die angegebene Hamming-Distanz von fünf, sechs, sieben oder acht. 291 von 640 Übergängen erhöhten vorübergehend die Energie; der ursprüngliche Bestwert blieb beim Vergleich erhalten. Die Startfolgen, Ziele und Zahlen der unterschiedlichen Betrachtungen (direkter Nachbar, Zustand in einer mehrstufigen Kette, bester Gesamtzustand) sind nicht gleichzusetzen. Alle akzeptierten Übergänge wurden nach dem Lauf mit einer zweiten ganzzahligen Korrelationsmethode nachgespielt.
3. **Vollständige Fünferprüfung.** Für jede Wahl von fünf verschiedenen Stellen liegt die neue Energie mindestens bei 17 369, also 1 236 über dem Startwert. Ein Zeuge sind die nullbasierten Stellen 91, 122, 219, 236 und 430. Das Branch-and-Bound-Verfahren deckt alle 152 068 649 040 Fünfergruppen ab; 211 wurden nach der Schrankenfilterung vollständig bewertet, zusätzlich wurde der angegebene Zeuge direkt nachgerechnet. Zusammen mit Lauf 2 ist dies ein striktes lokales Minimum für bis zu fünf Wechsel, kein Ausschluss von Verbesserungen ab sechs Wechseln.

## Warum die Fünferschranken gelten

Die Energieänderung einer Flipmenge ist multilinear in ihren Flip-Indikatoren und hat Grad höchstens vier. Schreibe die Koeffizienten als Einzelbeitrag $a$, Paarwechselwirkung $B$, Dreierterm $T$ und Viererterm $Q$. Beim Ausmultiplizieren der Autokorrelationsquadrate entsteht für vier verschiedene aufsteigende Positionen $a<b<c<d$ genau dann der Term $4s_as_bs_cs_d$, wenn $a+d=b+c$. Das erklärt den reinen Vierer-Flipkoeffizienten $Q=64s_as_bs_cs_d$ in diesem Fall; sonst ist er null. Für drei gegebene Stellen gibt es höchstens drei weitere Stellen, die solch ein Quartett ergänzen; der reine Dreierkoeffizient ist deshalb betragsmäßig höchstens 96. Die quadratischen Terme mit wiederholten Stellen tragen weder zu $T$ noch zu $Q$ bei. Einzel- und Paarwechselwirkungen werden aus den ursprünglichen, ganzzahlig berechneten Korrelationen gewonnen.

Sortiere alle Stellen für die Suche einmal in einer festen Reihenfolge (unabhängig von der physikalischen Positionsnummer). Sei $i,j,k$ ein Präfix, $u,v$ seien die zwei noch fehlenden späteren Stellen, und sei $D_3$ die exakte Energieänderung des Präfixes. Setze $B^i_{uv}=B_{uv}+T_{iuv}$ sowie $A^{ij}_u=a_u+B_{iu}+B_{ju}+T_{iju}$. Der exakte Einzelzuwachs nach drei Flips ist

$$A^{ijk}_u=A^{ij}_u+B^i_{ku}+T_{jku}+Q_{ijku}.$$

Das letzte Paar trägt über $B^i_{uv}$ hinaus genau zwei Dreierterme und drei Viererterme bei. Folglich ist

$$D_5\ge D_3 + A^{ijk}_u + A^{ijk}_v + B^i_{uv} - 384.$$

Ersetzt man in beiden Einzelzuwächsen zusätzlich die Terme $T_{jku}+Q_{ijku}$ durch ihr Minimum $-160$, entsteht eine gröbere, ebenfalls sichere Schranke mit Gesamtkorrektur $-704$. Eine Zeilenuntergrenze $r_u$ für $B^i_{uv}$ und die entsprechende Untergrenze $r_v$ liefern $B^i_{uv}\ge(r_u+r_v)/2$. Daher lassen sich ganze Präfixzweige durch Suffixminima verwerfen; für feinere Prüfungen nutzt man die beiden kleinsten zulässigen Werte von $2A^{ijk}_u+r_u$. Es werden ausschließlich Zweige verworfen, die einen direkt nachgerechneten, tatsächlich erreichbaren Wert nicht unterschreiten können. Der Rest wird mit den **exakten** Dreier- und Vierertermen bewertet. Dies erfordert keine Hypothese über die Verteilung der Energien. Für Sechser bis Achter wurde kein entsprechender Vollständigkeitsnachweis durchgeführt.

## Reproduktion

Im Materialordner `python gruppen_suche_5_bis_8.py` ausführen. Standardmäßig verwendet das Skript die Ergebnisdatei des vorangegangenen Laufs im Nachbarordner; alternativ mit `--start` den Pfad übergeben. Das Skript gibt JSON einschließlich der Vorzeichen, der 450 Korrelationen, der Zeugen, der 640 akzeptierten Schritte und der Schrankenstatistik aus. Kein Netz- oder GPU-Zugriff nötig. Der gespeicherte Bestwert wurde aus der zurückgelesenen Vorzeichenliste erneut mit Ganzzahlarithmetik geprüft.

Umgebung: NumPy 2.5.4, SciPy 1.18.0; FFT mit einem Worker. Stichproben: 312 direkte Energieprüfungen der Wechselwirkungsformel, 223 Prüfungen der Fünferschranken. Laufzeiten dieses Durchgangs: Direktsuche 3.65 s, Suchketten 5.56 s, vollständige Fünferprüfung 5.29 s.
