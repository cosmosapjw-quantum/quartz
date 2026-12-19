# C08 지연시간 진단

검색과 요청은 서로 다른 프로필이다. 아래 시간은 ms이며 동일 모델과 동일 입력을 양쪽에 사용했다. 진단자료는 확증 판정에서 제외한다.

| 모델 | 범위 | 부하 | 버전 | 요청 | 검색 p95 최악 | RTT p95 최악 | RTT p95 7군 평균 | 검색 12ms 초과 | 첫 블록 초과 | 중앙 시뮬레이션 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 171 | request | low | ref | 4500 | 7.1986 | 7.8664 | 6.6655 | 0 | 1 | 720 |
| 171 | request | low | cand | 4500 | 7.2008 | 8.0993 | 6.5130 | 0 | 1 | 847.5 |
| 171 | request | shared | ref | 4500 | 10.0541 | 10.6561 | 8.8425 | 27 | 191 | 256 |
| 171 | request | shared | cand | 4500 | 8.7555 | 9.4244 | 8.6927 | 8 | 140 | 357 |
| 171 | search | low | ref | 4500 | 7.8099 | 8.4959 | 6.9167 | 0 | 0 | 768 |
| 171 | search | low | cand | 4500 | 7.8091 | 8.6554 | 6.7523 | 0 | 0 | 922 |
| 171 | search | shared | ref | 4500 | 9.7860 | 10.8689 | 9.3601 | 22 | 163 | 311 |
| 171 | search | shared | cand | 4500 | 8.7475 | 9.9759 | 9.2048 | 18 | 118 | 430 |
| 174 | request | low | ref | 4500 | 7.2000 | 7.8684 | 6.5743 | 1 | 1 | 750.5 |
| 174 | request | low | cand | 4500 | 7.2002 | 8.0019 | 6.4365 | 0 | 0 | 864 |
| 174 | request | shared | ref | 4500 | 10.3929 | 10.9359 | 8.9505 | 26 | 250 | 240 |
| 174 | request | shared | cand | 4500 | 8.4710 | 9.3377 | 8.7543 | 15 | 160 | 360.5 |
| 174 | search | low | ref | 4500 | 7.8098 | 8.4974 | 6.9819 | 0 | 0 | 832 |
| 174 | search | low | cand | 4500 | 7.8084 | 8.6143 | 6.8096 | 0 | 0 | 960 |
| 174 | search | shared | ref | 4500 | 9.5936 | 10.3882 | 9.4067 | 24 | 191 | 304 |
| 174 | search | shared | cand | 4500 | 9.6877 | 10.7649 | 9.2773 | 19 | 121 | 416 |

## 후보의 저부하 결과

최악 lane의 p95를 각 블록 재표집에서 다시 계산했다. 표본 내 연속 블록의 상관 때문에 구간은 진단용이다.

| 모델·범위 | lane | 검색 p95 | RTT p95 | 중앙 시뮬레이션 |
|---|---|---:|---:|---:|
| 171.request.low | tictactoe | 2.5059 | 2.6534 | 1024 |
| 171.request.low | othello6 | 4.9915 | 5.4253 | 1024 |
| 171.request.low | othello8 | 5.4545 | 5.8695 | 1024 |
| 171.request.low | gravity_connect4 | 6.2038 | 6.5717 | 1024 |
| 171.request.low | hex5 | 7.1989 | 7.7201 | 784 |
| 171.request.low | chess | 7.1840 | 7.4608 | 221 |
| 171.request.low | gomoku7 | 7.2008 | 8.0993 | 698.5 |
| 171.request.low | gomoku15_omok | 7.1479 | 7.6720 | 72.5 |
| 171.request.low | go9_cn | 7.1742 | 7.6520 | 188 |
| 171.search.low | tictactoe | 2.3998 | 2.5424 | 1024 |
| 171.search.low | othello6 | 4.6167 | 4.9698 | 1024 |
| 171.search.low | othello8 | 5.5510 | 6.0291 | 1024 |
| 171.search.low | gravity_connect4 | 5.6581 | 5.9318 | 1024 |
| 171.search.low | hex5 | 7.8078 | 8.3519 | 864 |
| 171.search.low | chess | 7.7999 | 8.1464 | 253.5 |
| 171.search.low | gomoku7 | 7.8091 | 8.6554 | 704 |
| 171.search.low | gomoku15_omok | 7.7592 | 8.2567 | 83 |
| 171.search.low | go9_cn | 7.7928 | 8.3379 | 201 |
| 174.request.low | tictactoe | 2.2966 | 2.4087 | 1024 |
| 174.request.low | othello6 | 5.0086 | 5.4228 | 1024 |
| 174.request.low | othello8 | 5.2836 | 5.6917 | 1024 |
| 174.request.low | gravity_connect4 | 6.0288 | 6.3286 | 1024 |
| 174.request.low | hex5 | 7.1959 | 7.7821 | 800 |
| 174.request.low | chess | 7.1867 | 7.5317 | 241 |
| 174.request.low | gomoku7 | 7.2002 | 8.0019 | 741.5 |
| 174.request.low | gomoku15_omok | 7.1414 | 7.6027 | 76 |
| 174.request.low | go9_cn | 7.1769 | 7.6448 | 200 |
| 174.search.low | tictactoe | 2.4305 | 2.5614 | 1024 |
| 174.search.low | othello6 | 4.7522 | 5.0942 | 1024 |
| 174.search.low | othello8 | 5.4206 | 5.8740 | 1024 |
| 174.search.low | gravity_connect4 | 6.0050 | 6.4164 | 1024 |
| 174.search.low | hex5 | 7.8064 | 8.3806 | 893.5 |
| 174.search.low | chess | 7.8009 | 8.0561 | 296.5 |
| 174.search.low | gomoku7 | 7.8084 | 8.6143 | 752 |
| 174.search.low | gomoku15_omok | 7.7486 | 8.2332 | 79 |
| 174.search.low | go9_cn | 7.7901 | 8.3446 | 208 |

## 고정 작업량

명령어와 task-clock은 후보를 v1.1.0으로 나눈 값이다. 각 lane은 새 서버에서 16개 요청을 처리했으므로 시작 비용도 포함한다.

| lane | 명령어 비율 | task-clock 비율 |
|---|---:|---:|
| tictactoe | 1.06218 | 1.19113 |
| othello6 | 1.02186 | 0.98970 |
| othello8 | 0.99720 | 0.97758 |
| gravity_connect4 | 1.00157 | 1.03290 |
| hex5 | 1.01688 | 1.18220 |
| chess | 0.98221 | 0.91684 |
| gomoku7 | 0.91296 | 0.91454 |
| gomoku15_omok | 0.85244 | 0.83941 |
| go9_cn | 0.92579 | 0.92213 |

## 판정

확증 데이터는 열지 않았다. 대국 강도와 학습 효과는 미측정이다.
- 171.request.low rtt_upper 8.2025
- 174.request.low rtt_upper 8.06077
