# Release measurements by lane

Low-load confirmation shows client write-to-reply p95 in ms under the 1,250 microsecond request reserve. The two remaining time columns describe actual moves during the direct strength games under default search scope. These games include uncontrolled load and do not replace the fixed compatibility test. All 384 games per lane ended at terminal states.

| Lane | Combo171 RTT | Gen2 RTT | Direct search p95 | Direct RTT p95 | Opening clusters | W / D / L | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| tictactoe | 2.027 | 1.965 | 1.447 | 1.517 | 192 | 93 / 202 / 89 | 0.5052 |
| othello6 | 6.274 | 6.337 | 4.022 | 4.316 | 120 | 187 / 12 / 185 | 0.5026 |
| othello8 | 7.078 | 6.862 | 5.458 | 5.847 | 105 | 186 / 5 / 193 | 0.4909 |
| gravity_connect4 | 6.856 | 6.843 | 4.565 | 4.781 | 192 | 180 / 29 / 175 | 0.5065 |
| hex5 | 7.183 | 7.265 | 7.645 | 7.986 | 192 | 194 / 0 / 190 | 0.5052 |
| chess | 6.920 | 6.926 | 7.646 | 8.368 | 192 | 15 / 357 / 12 | 0.5039 |
| gomoku7 | 7.746 | 7.528 | 7.653 | 8.919 | 192 | 203 / 0 / 181 | 0.5286 |
| gomoku15_omok | 6.996 | 6.989 | 7.665 | 8.516 | 192 | 187 / 0 / 197 | 0.4870 |
| go9_cn | 7.118 | 7.144 | 7.651 | 9.431 | 192 | 192 / 0 / 192 | 0.5000 |
