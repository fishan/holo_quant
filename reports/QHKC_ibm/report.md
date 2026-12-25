# Слышит ли кубит, что делают с другим: пересчёт открытых данных IBM (таблицы прогона)

Коммит `38502c3e9f44f949a6ff8a33a7b304d7bbbde40c`, 14 с.

## Предсказания

| | Предсказание | Итог |
|---|---|---|
| I1 | the published count differences of all 2024 series are reproduced exactly | выполнено |
| I2 | sham speakers (settings of another job) are not heard: p < 0.01 no more often than nominal and no Bonferroni hit | выполнено |
| I3 | the effect is real and needs no entanglement: on each of the four processors of 2024 some listener hears its never entangled partner (Bonferroni, errors from the scatter between circuits) | выполнено |
| I4 | it is a resonance: without entanglement the shift is at least 5 times larger for pairs closer than 10 MHz than for pairs farther than 30 MHz | выполнено |
| I5 | listeners also hear qubits of other pairs, never entangled with them | **НЕ выполнено** |
| I6 | far from resonance (from 30 MHz) the same pairs hear more when they are entangled (sign-flip, p < 0.01) | выполнено |
| I7 | this excess has the pattern of a reading error that depends on the partner's outcome (shift proportional to the change of the correlation): no far link keeps a significant rest | выполнено |
| I8 | on ibm_kingston, the newest processor, no entangled partner is heard | выполнено |

## Пары по сериям

Тест a — пара запутана, b — те же кубиты без запутанности, c — без запутанности и дальше друг от друга; 25 — данные 2025 года (запутаны).

| Серия | связей (слушатель, говорящий) | сдвиг достоверен | средний сдвиг (СКЗ без шума) | наибольший | расписание читается по одному запуску, лучший AUC |
|---|---|---|---|---|---|
| kyoto/a | 26 | 17 | 0.530 % | 2.805 % | 0.995 |
| kyoto/b | 26 | 20 | 0.544 % | 2.272 % | 0.998 |
| kyoto/c | 18 | 12 | 0.135 % | 0.368 % | 0.678 |
| brisbane/a | 24 | 18 | 0.307 % | 1.140 % | 0.971 |
| brisbane/b | 24 | 11 | 0.209 % | 0.714 % | 0.859 |
| brisbane/c | 18 | 4 | 0.065 % | 0.255 % | 0.655 |
| sherbrooke/a | 26 | 14 | 1.026 % | 5.099 % | 1.000 |
| sherbrooke/b | 26 | 12 | 0.836 % | 3.079 % | 1.000 |
| sherbrooke/c | 16 | 3 | 0.016 % | 0.059 % | 0.541 |
| kyiv/a | 26 | 24 | 0.816 % | 2.723 % | 0.996 |
| kyiv/b | 26 | 26 | 0.659 % | 1.972 % | 0.953 |
| kyiv/c | 16 | 2 | 0.075 % | 0.323 % | 0.637 |
| brisbane25/a | 12 | 3 | 0.024 % | 0.088 % | 0.550 |
| sherbrooke25/a | 12 | 2 | 0.181 % | 0.774 % | 0.823 |
| torino25/a | 12 | 0 | 0.010 % | 0.037 % | 0.518 |
| kingston25/a | 12 | 0 | 0.001 % | 0.027 % | 0.513 |

Достоверность: p < 0.01 с поправкой Бонферрони внутри серии.

## Разность частот решает

| Разность частот, МГц | partner, entangled | partner, not entangled | stranger |
|---|---|---|---|
| 0–3 | 1.946 % (12 из 12) | 1.613 % (12 из 12) | 0.000 % (0 из 40) |
| 3–10 | 0.499 % (32 из 34) | 0.441 % (33 из 34) | 0.013 % (0 из 94) |
| 10–30 | 0.090 % (17 из 30) | 0.114 % (24 из 28) | 0.000 % (0 из 302) |
| 30–100 | 0.065 % (7 из 12) | 0.000 % (0 из 12) | 0.000 % (0 из 718) |
| 100–1000 | 0.048 % (4 из 14) | 0.012 % (0 из 16) | 0.000 % (0 из 1246) |

В скобках — достоверных связей. stranger — кубиты разных пар, никогда не запутанные между собой, в тех же запусках.

## Вдали от резонанса (от 30 МГц), одни и те же пары

| | запутаны | не запутаны |
|---|---|---|
| средний сдвиг | 0.056 % | 0.009 % |
| достоверных связей из 26 | 11 | 0 |

Превышение с запутанностью: p = 0.0006.

Связи, где после вычета ошибки чтения, зависящей от исхода партнёра, что-то осталось:

Нет.

## Чужие кубиты: 0 достоверных связей из 2400

| Слушатель ← говорящий | расстояние по чипу | разность частот, МГц | сдвиги, 10⁻⁴ | p |
|---|---|---|---|---|

## Контроль метода

Подставные говорящие (расписание другого запуска): p < 0.01 в 33 из 3200 связей, ожидается 32; наименьшее p = 8.2e-04.

![resonance](resonance.png)
