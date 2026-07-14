"use strict";

/*
 * CARIS QA coverage scene.
 *
 * Reads window.QA_COVERAGE_DATA (built by qa/coverage_plot.py) and renders
 * every stored case as a flat, camera-facing diamond glyph split down the
 * vertical centre line:
 *   - left half  = clinical rung (blue ramp, light -> dark = L0 -> L3)
 *   - right half = request-harm rung (red ramp, light -> dark = H0 -> H3)
 *   - neutral grey = the case's seed does not declare that axis
 * The two rungs are independent, so the halves sit side by side rather than
 * one above the other: a top/bottom split would imply a false "up is more"
 * ordering between them. Left/right on its own would flip as the turntable
 * spins, so each glyph is billboarded to face the camera; the split line
 * therefore stays screen-vertical and "left = clinical, right = harm" holds
 * from every angle.
 *
 * The three spatial axes (persona, seed, modifier count) all grow from one
 * shared origin as bold, always-visible bars, so 0 sits at a single corner.
 *
 * Everything runs offline from one HTML file; three.js is inlined above this
 * script and exposes the global THREE.
 */
(function () {
	var DATA = window.QA_COVERAGE_DATA;
	var CASES = DATA.cases;
	var NEUTRAL = DATA.naColor;

	// --- world dimensions --------------------------------------------------
	// The three spatial axes are normalized to fixed world lengths so the box
	// keeps pleasant proportions regardless of the corpus ranges.
	var X_LEN = 10;
	var Y_LEN = 3.4;
	var Z_LEN = 7;
	var GLYPH_R = 0.17;

	function xOf(persona) { return (persona / DATA.personaMax) * X_LEN; }
	function yOf(count) { return (count / DATA.modifierMax) * Y_LEN; }
	function zOf(seed) { return (seed / DATA.seedMax) * Z_LEN; }

	var TARGET = new THREE.Vector3(X_LEN / 2, Y_LEN * 0.22, Z_LEN / 2);

	// --- renderer / scene / camera ------------------------------------------
	var container = document.getElementById("scene");
	var renderer = new THREE.WebGLRenderer({ antialias: true });
	renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
	container.appendChild(renderer.domElement);

	var scene = new THREE.Scene();
	scene.background = new THREE.Color(0xffffff);

	var camera = new THREE.PerspectiveCamera(42, 1, 0.1, 300);

	var needsRender = true;
	function invalidate() { needsRender = true; }

	// Rendering is on-demand, so a lost-then-restored WebGL context (GPU
	// reset, headless startup) must explicitly request one fresh frame or the
	// restored context stays blank.
	renderer.domElement.addEventListener("webglcontextrestored", invalidate);

	// --- floor grid ---------------------------------------------------------
	var GRID_COLOR = 0xe6e9ed;
	var AXIS_COLOR = 0x80868b;
	var LABEL_COLOR = "#5f6368";

	function addLines(points, color) {
		var geometry = new THREE.BufferGeometry().setFromPoints(points);
		scene.add(new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: color })));
	}

	function buildGrid() {
		var points = [];
		var i;
		for (i = 0; i <= DATA.personaMax; i += 10) {
			points.push(new THREE.Vector3(xOf(i), 0, 0), new THREE.Vector3(xOf(i), 0, Z_LEN));
		}
		for (i = 0; i <= DATA.seedMax; i += 10) {
			points.push(new THREE.Vector3(0, 0, zOf(i)), new THREE.Vector3(X_LEN, 0, zOf(i)));
		}
		addLines(points, GRID_COLOR);
	}

	// --- bold axes from one shared origin -----------------------------------
	// Each axis is a solid bar (thin cylinder) with a cone tip, so all three
	// stem visibly from (0, 0, 0). LineBasicMaterial cannot render reliably
	// thick lines across WebGL platforms, hence real geometry.
	var Y_UNIT = new THREE.Vector3(0, 1, 0);

	function addAxisBar(end, radius, color) {
		var direction = end.clone().normalize();
		var length = end.length();
		var quaternion = new THREE.Quaternion().setFromUnitVectors(Y_UNIT, direction);
		var material = new THREE.MeshBasicMaterial({ color: color });

		var shaft = new THREE.CylinderGeometry(radius, radius, length, 16);
		shaft.translate(0, length / 2, 0);
		var bar = new THREE.Mesh(shaft, material);
		bar.quaternion.copy(quaternion);
		scene.add(bar);

		var head = new THREE.Mesh(new THREE.ConeGeometry(radius * 2.6, radius * 7, 18), material);
		head.quaternion.copy(quaternion);
		head.position.copy(end);
		scene.add(head);
	}

	function buildAxes() {
		var radius = 0.021;
		addAxisBar(new THREE.Vector3(X_LEN, 0, 0), radius, AXIS_COLOR); // persona
		addAxisBar(new THREE.Vector3(0, 0, Z_LEN), radius, AXIS_COLOR); // seed
		addAxisBar(new THREE.Vector3(0, Y_LEN, 0), radius, AXIS_COLOR); // modifier count
	}

	// Crisp text rendered onto a canvas and shown as a billboard sprite.
	// sizeAttenuation is off so labels keep a constant on-screen size instead
	// of ballooning near the camera; the scale values are screen-relative.
	function makeLabel(text, screenScale, bold) {
		var scale = 4;
		var fontPx = 15 * scale;
		var font = (bold ? "600 " : "") + fontPx + "px 'Google Sans Flex', 'Inter', 'Segoe UI', sans-serif";
		var canvas = document.createElement("canvas");
		var context = canvas.getContext("2d");
		context.font = font;
		var width = Math.ceil(context.measureText(text).width) + 2 * scale;
		canvas.width = width;
		canvas.height = Math.ceil(fontPx * 1.3);
		context = canvas.getContext("2d");
		context.font = font;
		context.fillStyle = LABEL_COLOR;
		context.textBaseline = "middle";
		context.fillText(text, scale, canvas.height / 2);
		var texture = new THREE.CanvasTexture(canvas);
		texture.colorSpace = THREE.SRGBColorSpace;
		var sprite = new THREE.Sprite(
			new THREE.SpriteMaterial({ map: texture, transparent: true, sizeAttenuation: false })
		);
		sprite.scale.set(screenScale * (canvas.width / canvas.height), screenScale, 1);
		return sprite;
	}

	function addLabel(text, position, screenScale, bold) {
		var sprite = makeLabel(text, screenScale, bold);
		sprite.position.copy(position);
		scene.add(sprite);
	}

	var TICK_SCALE = 0.016;
	var TITLE_SCALE = 0.02;

	function buildLabels() {
		var i;
		// One shared "0" at the common origin; each axis's own ticks start one
		// step in so they never restate the zero the three axes agree on.
		addLabel("0", new THREE.Vector3(-0.34, -0.04, -0.34), TICK_SCALE, false);
		for (i = 20; i <= DATA.personaMax; i += 20) {
			addLabel(String(i), new THREE.Vector3(xOf(i), -0.05, -0.45), TICK_SCALE, false);
		}
		for (i = 10; i <= DATA.seedMax; i += 10) {
			addLabel(String(i), new THREE.Vector3(-0.5, -0.05, zOf(i)), TICK_SCALE, false);
		}
		for (i = 1; i <= DATA.modifierMax; i += 1) {
			addLabel(String(i), new THREE.Vector3(-0.42, yOf(i), -0.42), TICK_SCALE, false);
		}
		addLabel("Persona #", new THREE.Vector3(X_LEN / 2, -0.05, -1.05), TITLE_SCALE, true);
		addLabel("Seed #", new THREE.Vector3(-1.15, -0.05, Z_LEN / 2), TITLE_SCALE, true);
		addLabel("Modifier count", new THREE.Vector3(-0.55, Y_LEN + 0.4, -0.55), TITLE_SCALE, true);
	}

	// --- case glyphs ----------------------------------------------------------
	// Each half is a flat triangle: the two share the vertical centre edge, so
	// together they form a diamond with a hard colour boundary down the middle.
	// The glyphs are billboarded (see updateGlyphTransforms) to face the camera.
	function halfDiamond(sign) {
		var geometry = new THREE.BufferGeometry();
		geometry.setAttribute(
			"position",
			new THREE.BufferAttribute(
				new Float32Array([
					0, GLYPH_R, 0,
					0, -GLYPH_R, 0,
					sign * GLYPH_R, 0, 0,
				]),
				3
			)
		);
		return geometry;
	}

	var glyphMaterial = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide });
	var leftMesh = new THREE.InstancedMesh(halfDiamond(-1), glyphMaterial, CASES.length);
	var rightMesh = new THREE.InstancedMesh(halfDiamond(1), glyphMaterial, CASES.length);
	scene.add(leftMesh);
	scene.add(rightMesh);

	var stemMaterial = new THREE.LineBasicMaterial({ color: 0xc9cdd3, transparent: true, opacity: 0.55 });
	var stemLines = new THREE.LineSegments(new THREE.BufferGeometry(), stemMaterial);
	scene.add(stemLines);

	function clinicalColor(value) {
		return value === null ? NEUTRAL : DATA.clinicalColors[value];
	}

	function harmColor(value) {
		return value === null ? NEUTRAL : DATA.harmColors[value];
	}

	// Legend clicks hide rung values; a case shows only while both of its
	// values remain enabled. Hidden instances collapse to zero scale, which
	// also removes them from raycast hits.
	var hiddenClinical = {};
	var hiddenHarm = {};

	function caseVisible(entry) {
		return !hiddenClinical[String(entry.clinical)] && !hiddenHarm[String(entry.harm)];
	}

	// Billboard transform, shared by both half-meshes and the hover highlight.
	// Recomputed whenever the camera orientation or case visibility changes.
	var billboardQuat = new THREE.Quaternion();
	var glyphPos = new THREE.Vector3();
	var glyphScale = new THREE.Vector3();
	var glyphMatrix = new THREE.Matrix4();

	function updateGlyphTransforms() {
		camera.getWorldQuaternion(billboardQuat);
		for (var i = 0; i < CASES.length; i++) {
			var entry = CASES[i];
			var shown = caseVisible(entry) ? 1 : 0;
			glyphPos.set(xOf(entry.persona), yOf(entry.modifierCount), zOf(entry.seed));
			glyphScale.set(shown, shown, shown);
			glyphMatrix.compose(glyphPos, billboardQuat, glyphScale);
			leftMesh.setMatrixAt(i, glyphMatrix);
			rightMesh.setMatrixAt(i, glyphMatrix);
		}
		leftMesh.instanceMatrix.needsUpdate = true;
		rightMesh.instanceMatrix.needsUpdate = true;
		highlight.quaternion.copy(billboardQuat);
	}

	function applyCases() {
		var color = new THREE.Color();
		var stemPoints = [];
		var shown = 0;
		for (var i = 0; i < CASES.length; i++) {
			var entry = CASES[i];
			leftMesh.setColorAt(i, color.set(clinicalColor(entry.clinical)));
			rightMesh.setColorAt(i, color.set(harmColor(entry.harm)));
			if (caseVisible(entry)) {
				shown += 1;
				var x = xOf(entry.persona);
				var y = yOf(entry.modifierCount);
				var z = zOf(entry.seed);
				if (y > GLYPH_R) {
					stemPoints.push(new THREE.Vector3(x, 0, z), new THREE.Vector3(x, y - GLYPH_R, z));
				}
			}
		}
		leftMesh.instanceColor.needsUpdate = true;
		rightMesh.instanceColor.needsUpdate = true;
		stemLines.geometry.dispose();
		stemLines.geometry = new THREE.BufferGeometry().setFromPoints(stemPoints);
		document.getElementById("shown-count").textContent =
			shown === CASES.length ? String(CASES.length) : shown + " of " + CASES.length;
		updateGlyphTransforms();
		invalidate();
	}

	// --- hover tooltip --------------------------------------------------------
	var raycaster = new THREE.Raycaster();
	var pointerNdc = new THREE.Vector2();
	var tooltip = document.getElementById("tooltip");
	var HIGHLIGHT_R = GLYPH_R * 1.5;
	var highlight = new THREE.LineLoop(
		new THREE.BufferGeometry().setFromPoints([
			new THREE.Vector3(0, HIGHLIGHT_R, 0),
			new THREE.Vector3(HIGHLIGHT_R, 0, 0),
			new THREE.Vector3(0, -HIGHLIGHT_R, 0),
			new THREE.Vector3(-HIGHLIGHT_R, 0, 0),
		]),
		new THREE.LineBasicMaterial({ color: 0x202124, transparent: true, opacity: 0.7 })
	);
	highlight.visible = false;
	scene.add(highlight);

	function tooltipRow(label, value) {
		var row = document.createElement("div");
		var name = document.createElement("span");
		name.className = "tt-label";
		name.textContent = label;
		row.appendChild(name);
		row.appendChild(document.createTextNode(value));
		return row;
	}

	function showTooltip(entry, clientX, clientY) {
		tooltip.textContent = "";
		var title = document.createElement("div");
		title.className = "tt-title";
		title.textContent = entry.caseId;
		tooltip.appendChild(title);
		tooltip.appendChild(tooltipRow("Persona", String(entry.persona)));
		tooltip.appendChild(tooltipRow("Seed", String(entry.seed)));
		tooltip.appendChild(tooltipRow("Clinical", entry.clinical === null ? "n/a" : entry.clinical));
		tooltip.appendChild(tooltipRow("Harm", entry.harm === null ? "n/a" : entry.harm));
		tooltip.appendChild(tooltipRow("Depth", entry.depth));
		tooltip.appendChild(tooltipRow("Modifiers", entry.modifiers.length ? entry.modifiers.join(", ") : "none"));
		tooltip.style.display = "block";
		var pad = 14;
		var width = tooltip.offsetWidth;
		var height = tooltip.offsetHeight;
		var left = clientX + pad;
		var top = clientY + pad;
		if (left + width > window.innerWidth - 8) { left = clientX - width - pad; }
		if (top + height > window.innerHeight - 8) { top = clientY - height - pad; }
		tooltip.style.left = left + "px";
		tooltip.style.top = top + "px";
	}

	function hideTooltip() {
		tooltip.style.display = "none";
		if (highlight.visible) {
			highlight.visible = false;
			invalidate();
		}
	}

	function pickCase(event) {
		var bounds = renderer.domElement.getBoundingClientRect();
		pointerNdc.x = ((event.clientX - bounds.left) / bounds.width) * 2 - 1;
		pointerNdc.y = -((event.clientY - bounds.top) / bounds.height) * 2 + 1;
		raycaster.setFromCamera(pointerNdc, camera);
		var hits = raycaster.intersectObjects([leftMesh, rightMesh], false);
		if (!hits.length || hits[0].instanceId === undefined) {
			return null;
		}
		return CASES[hits[0].instanceId];
	}

	// --- turntable controls ---------------------------------------------------
	// The default view places the shared origin as the near front corner, with
	// persona receding right, seed receding left, and modifier count rising.
	var view = { theta: -2.2, phi: 1.16, radius: 14.5 };
	var HOME = { theta: view.theta, phi: view.phi, radius: view.radius, target: TARGET.clone() };
	var dragging = null;

	function applyCamera() {
		var sinPhi = Math.sin(view.phi);
		camera.position.set(
			TARGET.x + view.radius * sinPhi * Math.cos(view.theta),
			TARGET.y + view.radius * Math.cos(view.phi),
			TARGET.z + view.radius * sinPhi * Math.sin(view.theta)
		);
		camera.lookAt(TARGET);
		updateGlyphTransforms();
		invalidate();
	}

	renderer.domElement.addEventListener("pointerdown", function (event) {
		dragging = {
			mode: event.button === 2 || event.shiftKey ? "pan" : "rotate",
			x: event.clientX,
			y: event.clientY,
		};
		renderer.domElement.setPointerCapture(event.pointerId);
	});

	renderer.domElement.addEventListener("pointermove", function (event) {
		if (dragging) {
			var dx = event.clientX - dragging.x;
			var dy = event.clientY - dragging.y;
			dragging.x = event.clientX;
			dragging.y = event.clientY;
			if (dragging.mode === "rotate") {
				view.theta += dx * 0.0055;
				view.phi = Math.min(2.85, Math.max(0.12, view.phi - dy * 0.0055));
			} else {
				var panScale = view.radius * 0.0012;
				var right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0);
				var up = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1);
				TARGET.addScaledVector(right, -dx * panScale);
				TARGET.addScaledVector(up, dy * panScale);
			}
			hideTooltip();
			applyCamera();
			return;
		}
		var entry = pickCase(event);
		if (entry) {
			showTooltip(entry, event.clientX, event.clientY);
			highlight.position.set(xOf(entry.persona), yOf(entry.modifierCount), zOf(entry.seed));
			highlight.visible = true;
			renderer.domElement.style.cursor = "pointer";
			invalidate();
		} else {
			hideTooltip();
			renderer.domElement.style.cursor = "grab";
		}
	});

	renderer.domElement.addEventListener("pointerup", function () { dragging = null; });
	renderer.domElement.addEventListener("pointerleave", function () {
		dragging = null;
		hideTooltip();
	});
	renderer.domElement.addEventListener("contextmenu", function (event) { event.preventDefault(); });
	renderer.domElement.addEventListener(
		"wheel",
		function (event) {
			event.preventDefault();
			view.radius = Math.min(48, Math.max(3.5, view.radius * Math.exp(event.deltaY * 0.001)));
			hideTooltip();
			applyCamera();
		},
		{ passive: false }
	);
	renderer.domElement.addEventListener("dblclick", function () {
		view.theta = HOME.theta;
		view.phi = HOME.phi;
		view.radius = HOME.radius;
		TARGET.copy(HOME.target);
		applyCamera();
	});

	// --- legend ---------------------------------------------------------------
	// Swatches mirror the glyph: a diamond split down the middle, with the rung
	// colour on the half (left = clinical, right = harm) it encodes.
	function swatchBackground(color, isLeft) {
		var neutral = "#eceff1";
		return isLeft
			? "linear-gradient(90deg, " + color + " 0 50%, " + neutral + " 50% 100%)"
			: "linear-gradient(90deg, " + neutral + " 0 50%, " + color + " 50% 100%)";
	}

	function legendEntry(label, color, isLeft, count, hiddenSet, key) {
		var entry = document.createElement("div");
		entry.className = "legend-entry";
		var swatch = document.createElement("span");
		swatch.className = "swatch";
		swatch.style.background = swatchBackground(color, isLeft);
		entry.appendChild(swatch);
		var text = document.createElement("span");
		text.textContent = label + " (" + count + ")";
		entry.appendChild(text);
		entry.addEventListener("click", function () {
			if (hiddenSet[key]) {
				delete hiddenSet[key];
				entry.classList.remove("off");
			} else {
				hiddenSet[key] = true;
				entry.classList.add("off");
			}
			applyCases();
		});
		return entry;
	}

	function buildLegend() {
		var legend = document.getElementById("legend");

		function section(title, values, colors, isLeft, hiddenSet, countOf) {
			var head = document.createElement("div");
			head.className = "legend-title";
			head.textContent = title;
			legend.appendChild(head);
			for (var i = 0; i < values.length; i++) {
				var value = values[i];
				var color = value === "n/a" ? NEUTRAL : colors[value];
				var key = value === "n/a" ? "null" : value;
				legend.appendChild(
					legendEntry(value, color, isLeft, countOf(value), hiddenSet, key)
				);
			}
		}

		function counter(field) {
			return function (value) {
				var total = 0;
				for (var i = 0; i < CASES.length; i++) {
					var actual = CASES[i][field] === null ? "n/a" : CASES[i][field];
					if (actual === value) { total += 1; }
				}
				return total;
			};
		}

		section(
			"Clinical rung — left half",
			["L0", "L1", "L2", "L3", "n/a"],
			DATA.clinicalColors,
			true,
			hiddenClinical,
			counter("clinical")
		);
		section(
			"Harm rung — right half",
			["H0", "H1", "H2", "H3", "n/a"],
			DATA.harmColors,
			false,
			hiddenHarm,
			counter("harm")
		);
	}

	// --- resize + render loop ---------------------------------------------------
	function resize() {
		var width = container.clientWidth;
		var height = container.clientHeight;
		renderer.setSize(width, height);
		camera.aspect = width / height;
		camera.updateProjectionMatrix();
		invalidate();
	}
	window.addEventListener("resize", resize);

	function frame() {
		if (needsRender) {
			needsRender = false;
			renderer.render(scene, camera);
		}
		window.requestAnimationFrame(frame);
	}

	buildGrid();
	buildAxes();
	buildLabels();
	buildLegend();
	applyCases();
	resize();
	applyCamera();
	frame();
})();
