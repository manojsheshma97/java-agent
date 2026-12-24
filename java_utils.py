"""
java_utils.py — Java/Maven/Gradle project introspection utilities.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional


def detect_build_tool(project_root: Path) -> Optional[str]:
    if (project_root / "pom.xml").exists():
        return "maven"
    if (project_root / "build.gradle").exists() or (project_root / "build.gradle.kts").exists():
        return "gradle"
    return None


def detect_build_command(project_root: Path) -> str:
    tool = detect_build_tool(project_root)
    if tool == "maven":
        mvnw = project_root / "mvnw"
        return "./mvnw" if mvnw.exists() else "mvn"
    if tool == "gradle":
        gradlew = project_root / "gradlew"
        return "./gradlew" if gradlew.exists() else "gradle"
    return "mvn"  # default assumption for Java projects


def parse_pom(project_root: Path) -> dict:
    pom = project_root / "pom.xml"
    if not pom.exists():
        return {}
    try:
        tree = ET.parse(pom)
        root = tree.getroot()
        # Strip namespace
        ns = re.match(r"\{.*\}", root.tag)
        ns_str = ns.group(0) if ns else ""

        def tag(name: str) -> str:
            return f"{ns_str}{name}"

        info: dict = {}
        for field in ["groupId", "artifactId", "version", "name", "description"]:
            el = root.find(tag(field))
            if el is not None and el.text:
                info[field] = el.text.strip()

        # Java version from properties
        props = root.find(tag("properties"))
        if props is not None:
            for child in props:
                local = child.tag.replace(ns_str, "")
                if "java" in local.lower() and child.text:
                    info["javaVersion"] = child.text.strip()
                    break

        # Spring Boot parent
        parent = root.find(tag("parent"))
        if parent is not None:
            parent_artifact = parent.find(tag("artifactId"))
            if parent_artifact is not None and "spring-boot" in (parent_artifact.text or ""):
                parent_version = parent.find(tag("version"))
                info["springBootVersion"] = (parent_version.text or "").strip()

        # Dependencies (first 10)
        deps_el = root.find(f".//{tag('dependencies')}")
        if deps_el is not None:
            deps = []
            for dep in list(deps_el)[:10]:
                a = dep.find(tag("artifactId"))
                if a is not None and a.text:
                    deps.append(a.text.strip())
            info["dependencies"] = deps

        return info
    except Exception:
        return {}


def summarise_project(project_root: Path) -> str:
    """Return a compact human-readable summary of the Java project."""
    lines = []
    root = project_root

    build_tool = detect_build_tool(root)
    lines.append(f"Build tool: {build_tool or 'unknown'}")

    if build_tool == "maven":
        pom_info = parse_pom(root)
        if pom_info:
            lines.append(f"Artifact: {pom_info.get('groupId','?')}:{pom_info.get('artifactId','?')} v{pom_info.get('version','?')}")
            if "springBootVersion" in pom_info:
                lines.append(f"Spring Boot: {pom_info['springBootVersion']}")
            if "javaVersion" in pom_info:
                lines.append(f"Java version: {pom_info['javaVersion']}")
            if "dependencies" in pom_info:
                lines.append(f"Key deps: {', '.join(pom_info['dependencies'][:6])}")

    # Count Java files
    java_files = list(root.glob("src/**/*.java"))
    lines.append(f"Java source files: {len(java_files)}")

    # Detect main package
    main_src = root / "src" / "main" / "java"
    if main_src.exists():
        packages = set()
        for jf in main_src.glob("**/*.java"):
            try:
                text = jf.read_text(encoding="utf-8", errors="ignore")
                m = re.search(r"^package\s+([\w.]+);", text, re.MULTILINE)
                if m:
                    packages.add(m.group(1))
            except Exception:
                pass
        if packages:
            # Find common prefix
            parts_list = [p.split(".") for p in packages]
            common = parts_list[0]
            for parts in parts_list[1:]:
                shared = 0
                while shared < min(len(common), len(parts)) and common[shared] == parts[shared]:
                    shared += 1
                common = common[:shared]
            if common:
                lines.append(f"Base package: {'.'.join(common)}")

    # Detect test framework
    test_files = list(root.glob("src/test/**/*.java"))
    lines.append(f"Test files: {len(test_files)}")

    return "\n".join(lines)
