# Chromia

**Global Chrome Mapping**: cromo no estilo do PS2 que reage à luz real da cena.
Rust puro, em tempo real, na CPU.

*[Read in English](README.md)*

| Cromo de PS2 | Chromia |
| --- | --- |
| ![O mesmo céu em todo objeto](docs/ps2.png) | ![Cromo que pega as cores da sala](docs/hybrid.png) |

Os jogos de PS2 imitavam metal com uma textura pequena e pré-renderizada. Ela é
nítida e quase de graça, mas fica igual em qualquer sala. O Chromia mantém essa
textura nítida e a ilumina com iluminação global calculada a cada quadro. Assim, o
cromo pega a parede vermelha, a verde, os outros objetos e até o painel laranja que
está 20 metros atrás da câmera.

> **Situação: protótipo.** A técnica funciona e tem testes. A API ainda vai mudar.

## Como testar

Você precisa do [Rust](https://rustup.rs) 1.87 ou mais novo.

```sh
cargo demo
```

| Tecla | Ação |
| --- | --- |
| `1` `2` `3` | Só PS2, só voxels, híbrido |
| `V` | Fonte da luz: híbrida, só clipmap, só octree |
| `C` | Próximo estilo de cromo |
| `W` `A` `S` `D`, `Q` `E`, setas | Andar e olhar |
| `Espaço`, `Esc` | Pausar, sair |

Também funciona sem janela:

```sh
cargo demo --shot frame.png --size 640x480   # salva um quadro
cargo demo --map chrome.png --preset y2k     # salva só a textura de cromo
cargo demo --bench 300                       # mede a velocidade
```

## Como funciona

```
objetos que se movem ──> clipmap (estilo VXGI), perto da câmera ─┐
                                                                 ├─> cone tracing ─┐
cenário parado ────────> octree esparsa (estilo SVOGI), longe ───┘                 ├─> cromo
                                                                                   │
mapa de cromo procedural (estilo PS2), gerado uma vez ─────────────────────────────┘
```

1. **Mapa de cromo.** Uma fórmula desenha o horizonte, as ondulações e as luzes de
   estúdio numa textura pequena, uma única vez. A mesma seed sempre gera a mesma imagem.
2. **Clipmap.** Três grades de 32³, uma dentro da outra, seguem a câmera. Elas são
   refeitas o tempo todo, por isso enxergam o que se move.
3. **Octree.** Cobre todo o cenário parado. O formato é montado uma vez, e a luz é
   atualizada a cada quatro quadros.
4. **Cone tracing.** Os cones leem o clipmap perto e passam aos poucos pra octree
   longe. Depois, o mapa de cromo redesenha essa luz com formas nítidas.

Cada metade cobre o que falta na outra:

| Só clipmap | Só octree |
| --- | --- |
| ![Sem o painel laranja](docs/light-clipmap.png) | ![Sem a argola no reflexo da esfera](docs/light-octree.png) |
| O painel laranja distante some | A argola, que se move, some do reflexo da esfera |

## Estilos

![Classic, gold, liquid e Y2K](docs/presets.png)

`classic`, `gold`, `liquid` e `y2k`. Todos os valores podem ser mudados em `ChromeParams`.

## Velocidade

Média de 300 quadros da demo num Intel Core i7-8700 (6 núcleos, 2017), sem janela:

| Resolução | Luz | Imagem | Total |
| --- | --- | --- | --- |
| 320x224 | 1,8 ms | 10,0 ms | 85 fps |
| 448x336 (padrão) | 1,8 ms | 18,0 ms | 51 fps |
| 512x448 | 1,8 ms | 27,4 ms | 34 fps |
| 640x448 | 1,8 ms | 31,6 ms | 30 fps |

Compilar com `RUSTFLAGS="-C target-cpu=native"` deixou uns 10% mais rápido aqui.

## Como usar no seu projeto

A técnica inteira está em [`src/lib.rs`](src/lib.rs), sem dependências e sem
`unsafe`. Adicione o repositório como dependência Git ou copie esse arquivo.

Implemente o trait `Scene` (distância até a superfície mais próxima, o material dela
e a luz direta) e depois:

```rust
let map = ChromeMap::generate(&Preset::Classic.params(), 256);
let mut volume = HybridVolume::new(&scene, VolumeConfig::default(), camera);

// a cada quadro
volume.update(&scene, camera);
let bounced = volume.irradiance(point, normal);
let chrome = shade_chrome(&map, &volume, ChromeMode::Hybrid, &view, point, normal, ray);
```

Veja um exemplo completo em [`examples/demo`](examples/demo).

## Limites

- O reflexo dos objetos reais é borrado. As linhas nítidas vêm do mapa de cromo.
- A luz pode vazar por paredes mais finas que um voxel (12,5 cm perto da câmera).
- Objetos pequenos e próximos soltam luz indireta demais, até cerca do dobro.
- A luz só rebate uma vez.
- Roda na CPU. Resoluções altas pediriam uma versão pra GPU.

## Referências

- Crassin et al., *Interactive Indirect Illumination Using Voxel Cone Tracing* (2011),
  a base do SVOGI.
- NVIDIA VXGI, que trocou a octree por um clipmap.

O Chromia é uma implementação independente, sem relação com a blockchain Chromia, a
NVIDIA ou a Sony.

## Licença

[MIT](LICENSE)
