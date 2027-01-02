// Draws ```mermaid code blocks as inline SVG while the site is built, so pages need no script for
// them. The colours are CSS variables (--mermaid-*, set in theme.css) and follow the theme. A
// diagram Mermaid can't read fails the build, naming the page and line.
import { readFileSync } from 'node:fs';
import mermaid from 'mermaid';
import { visit } from 'unist-util-visit';

// The widths of the site's font, so that boxes fit their text. Made with
// `npx mermaid font-table <inter-latin-wght-normal.woff2> --weight 400,700 --family "Inter Variable"`.
const inter = JSON.parse(readFileSync(new URL('./inter-font-table.json', import.meta.url), 'utf8'));

// On a narrow screen a diagram shrinks to this share of its size, then scrolls sideways.
const SMALLEST = 0.8;

mermaid.initialize({ securityLevel: 'strict', fontFamily: 'Inter Variable', fontTables: [inter] });

export default function remarkMermaid() {
	return async (tree, file) => {
		const blocks = [];
		visit(tree, 'code', (node, index, parent) => {
			if (node.lang === 'mermaid') blocks.push({ node, index, parent });
		});
		for (const [i, { node, index, parent }] of blocks.entries()) {
			let drawn;
			try {
				drawn = await mermaid.render(`diagram-${i + 1}`, node.value);
			} catch (error) {
				file.fail(`Mermaid can't draw this diagram: ${error.message}`, node);
			}
			const width = Math.round(drawn.width * SMALLEST);
			parent.children[index] = {
				type: 'html',
				value: `<div class="gf-diagram not-content" tabindex="0" style="--gf-diagram-min:${width}px">${drawn.svg}</div>`,
			};
		}
	};
}
